"""Lower-boundary scheme 2: continuous internal-divider tracking and consensus."""

import itertools

import numpy as np

from .slot_boundary import BoundaryOptions, _line, _map, _prepare_patch
from .slot_detection import PreprocessingOptions, processed_signal
from tube_sorting.common.workflow.types import slot_indices


MAXIMUM_TRACKING_OFFSET_PX = 8


def track_divider(gx, gy, valid, hint, anchor_y, options, *, previous_line=None):
    """Confirm an upper ridge, follow it downward, and stop at sustained decay.

    Absolute disappearance and relative decay supply alternative endpoints on
    the same tracked branch. A gap cannot restart the track on a lower fragment.
    """
    pitch = options.pitch_px
    vertical = abs(gx).copy()
    vertical[abs(gy) > abs(gx) * .7] = 0
    seeds = []
    for high, low in ((1.15, .55), (.95, .40), (1.05, .65), (.65, .25), (.50, .15)):
        rows = np.arange(round(anchor_y-high*pitch), round(anchor_y-low*pitch)+1)
        seed_hint, seed_radius = hint, .30 * pitch
        if previous_line is not None:
            seed_hint = (previous_line["intercept"]
                         + previous_line["slope"] * (rows.mean() - previous_line["origin"]))
            seed_radius = MAXIMUM_TRACKING_OFFSET_PX
        line = _line(vertical.T, valid.T, rows, seed_hint, seed_radius, options)
        if line is None:
            continue
        if previous_line is not None and abs(line["intercept"] - seed_hint) > seed_radius:
            continue
        if line['coverage'] < .45 or line['rms_rectified_px'] > 1.5 or abs(line['slope']) > .18:
            continue
        points = np.array(line['support_independent_dependent'])
        if len(points) < 12 or np.ptp(points[:, 0]) < 12:
            continue
        merit = line['coverage'] - .015*abs(line['intercept']-seed_hint) - .1*line['rms_rectified_px']
        if line['ambiguous']:
            merit -= .25
        seeds.append((merit, line))
    if not seeds:
        return {'line': None, 'trace': [], 'candidates': [], 'rejection_reasons': ['upper_ridge_not_confirmed']}
    line = max(seeds,key=lambda item:item[0])[1]
    support = np.array(line['support_independent_dependent'])
    start = max(round(anchor_y-1.15*pitch), round(np.percentile(support[:,0],20)))
    end = min(gx.shape[0]-4, round(anchor_y+.55*pitch))
    trace=[]
    current=None
    for y in range(start,end+1):
        model = line['intercept'] + line['slope']*(y-line['origin'])
        prediction = model if current is None else .75*(current+line['slope'])+.25*model
        xs = np.arange(round(prediction)-3,round(prediction)+4)
        xs = xs[(xs>=2)&(xs<gx.shape[1]-2)]
        xs = xs[valid[y,xs]]
        if len(xs)==0:
            break
        # Preserve the branch near its prediction. At tapered tips keep Gx even
        # if Gy becomes comparable; horizontal-only edges cannot support Gx.
        values=abs(gx[y,xs])
        merit=values-.5*abs(xs-prediction)
        x=int(xs[np.argmax(merit)])
        strength=float(abs(gx[y,x]))
        if abs(x-model)>MAXIMUM_TRACKING_OFFSET_PX:
            break
        trace.append([float(x),float(y),strength])
        if strength>=options.minimum_gradient:
            current=float(x)
        else:
            current=prediction
    if len(trace)<15:
        return {'line':line,'trace':trace,'candidates':[],'rejection_reasons':['tracking_span_too_short']}
    trace=np.array(trace)
    strengths=trace[:,2]
    smooth=np.array([np.median(strengths[max(0,i-2):min(len(trace),i+3)]) for i in range(len(trace))])
    # Reference strength only from the confirmed upper segment, never the bottom.
    upper=trace[:,1] <= min(anchor_y-.55*pitch,start+24)
    reference=float(np.percentile(strengths[upper],65)) if upper.sum()>=5 else float(np.percentile(strengths[:15],65))
    candidates=[]
    minimum_y=anchor_y-.70*pitch
    for fraction in (0., .20, .30, .45, .60):
        threshold=max(options.minimum_gradient,fraction*reference)
        weak=smooth<threshold
        for i in range(5,len(trace)-5):
            # Stop at first persistent decay connected to prior ridge evidence.
            if weak[i:i+5].sum()>=4 and np.count_nonzero(smooth[max(0,i-15):i]>=threshold)>=6:
                if trace[i,1]<minimum_y:
                    break  # An early break cannot restart on a later fragment.
                before=float(np.median(smooth[max(0,i-10):i]))
                after=float(np.median(smooth[i:i+5]))
                point=trace[max(0,i-1),:2]
                if any(abs(point[1]-other['point'][1])<2 for other in candidates):
                    break
                candidates.append({'point':point.tolist(),'threshold':threshold,'relative_fraction':fraction,
                                   'strength_before':before,'strength_after':after,
                                   'decay':max(0.,1-after/max(before,1e-6))})
                break
    if candidates:
        # Retain the five weak rows that confirm termination, then stop.
        final_y = max(c['point'][1] for c in candidates) + 5
        trace = trace[trace[:,1] <= final_y]
    return {'line':line,'trace':trace.tolist(),'reference_strength':reference,
            'candidates':candidates,'rejection_reasons':[] if candidates else ['no_connected_ridge_termination']}


def consensus(columns, pitch=80, tolerance=3.):
    """One vote per divider; select a common line from alternative decay points."""
    pool=[(i,candidate) for i,col in enumerate(columns) for candidate in col.get('candidates',[])]
    hypotheses=[]
    for (ia,a),(ib,b) in itertools.combinations(pool,2):
        if ia==ib or abs(a['point_common'][0]-b['point_common'][0])<pitch*.7:
            continue
        slope=(b['point_common'][1]-a['point_common'][1])/(b['point_common'][0]-a['point_common'][0])
        if abs(slope)>.18:
            continue
        intercept=a['point_common'][1]-slope*a['point_common'][0]
        selected=[]
        for i,col in enumerate(columns):
            near=[]
            for c in col.get('candidates',[]):
                x,y=c['point_common'];residual=abs(y-slope*x-intercept)
                if residual<=tolerance:
                    near.append((residual-.2*c['decay'],c))
            if near:
                selected.append((i,min(near,key=lambda t:t[0])[1]))
        if len(selected)<3:
            continue
        points=np.array([c['point_common'] for _,c in selected])
        if np.ptp(points[:,0])<pitch:
            continue
        residual=abs(points[:,1]-slope*points[:,0]-intercept)
        score=(len(selected),float(np.ptp(points[:,0])),float(np.mean([c['decay'] for _,c in selected]))-.1*float(residual.mean()))
        hypotheses.append((score,selected))
    if not hypotheses:
        return None,[]
    selected=max(hypotheses,key=lambda h:h[0])[1]
    for _ in range(3):
        points=np.array([c['point_common'] for _,c in selected])
        slope,intercept=np.linalg.lstsq(np.c_[points[:,0],np.ones(len(points))],points[:,1],rcond=None)[0]
        selected=[(i,c) for i,c in selected if abs(c['point_common'][1]-slope*c['point_common'][0]-intercept)<=tolerance]
        if len(selected)<3:
            return None,[]
    points=np.array([c['point_common'] for _,c in selected])
    if abs(slope)>.18 or np.ptp(points[:,0])<pitch:
        return None,[]
    residual=points[:,1]-slope*points[:,0]-intercept
    return {'equation':'y = slope*x + intercept','slope':float(slope),'intercept':float(intercept),
            'inlier_count':len(selected),'rms_rectified_px':float(np.sqrt(np.mean(residual**2))),
            'x_range':[float(points[:,0].min()),float(points[:,0].max())]},selected


def lower_method(slot):
    """The last physical row is K (row labels omit I)."""
    row, _ = slot_indices(slot)
    return "scheme2_tracked_column_endpoints" if row == 9 else "scheme1_horizontal_gradient"


def extract_tracked_lower(image, transform, anchor, width, slot, options=None, *, endpoint_band_px=None,
                          previous_divider_lines=None):
    """Infer the bottom independently of the final target left/right side fits."""
    options = options or BoundaryOptions()
    preprocessing = PreprocessingOptions()
    _, column = slot_indices(slot)
    previous_divider_lines = previous_divider_lines or {}
    columns = []
    for divider in range(1, 10):
        name = f"{divider}|{divider+1}"
        dx = (divider-column-.5)*options.pitch_px
        local_transform = np.array([[1.,0,-dx],[0,1.,0],[0,0,1.]]) @ transform
        _, patch, valid, _, gx, gy, _ = _prepare_patch(
            image, local_transform, anchor, width, options, content_mask=False,
            signal_transform=lambda p: processed_signal(p, preprocessing))
        previous = previous_divider_lines.get(name)
        # For this slot each divider patch has the same rack-plane coordinates
        # across frames. Its previous fit can seed the new search directly.
        entry = track_divider(gx, gy, valid, anchor[0], anchor[1], options, previous_line=previous)
        if endpoint_band_px is not None:
            entry["candidates"] = [candidate for candidate in entry["candidates"]
                                   if abs(candidate["point"][1] - anchor[1]) <= endpoint_band_px]
        entry["divider"] = name
        entry["prior_seed_used"] = previous is not None
        entry["image_to_local_rectified"] = local_transform.tolist()
        for candidate in entry["candidates"]:
            local = np.array(candidate["point"])
            candidate["point_common"] = (local+[dx,0]).tolist()
            candidate["point_uv"] = _map([local], np.linalg.inv(local_transform))[0].tolist()
        columns.append(entry)
    fit, selected = consensus(columns, options.pitch_px)
    reasons, line = [], None
    if fit is None:
        reasons.append("fewer_than_three_consistent_tracked_column_endpoints")
    else:
        if fit["rms_rectified_px"] > options.maximum_fit_rms_px:
            reasons.append("tracked_lower_bad_fit")
        for index, candidate in selected:
            columns[index]["selected_endpoint"] = candidate
        support = [candidate["point_common"] for _,candidate in selected]
        line = {**fit, "origin": 0., "support_points_rectified": support,
                "method": "scheme2_tracked_column_endpoints"}
    return {"method": "scheme2_tracked_column_endpoints", "line": line,
            "columns": columns, "rejection_reasons": reasons,
            "dependencies": "internal divider gradients only; no final target side fits",
            "tracking_options": {"search_radius_px":3,"maximum_tracking_offset_px":MAXIMUM_TRACKING_OFFSET_PX,
                                 "decay_fractions":[0.,.20,.30,.45,.60],
                                 "consensus_tolerance_px":3.,"minimum_distinct_columns":3}}
