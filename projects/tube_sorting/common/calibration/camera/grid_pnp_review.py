"""Offline, operator-labelled grid validation of three ArUco pose solutions."""

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from .rack_pose import load_observation, rack_model
from .records import camera_signature, checked_reference, file_reference, stationary_pair
from .transforms import inverse, pose_distance, rigid, transform_points
from tube_sorting.common.vision.observation.inputs import normalize_camera
from tube_sorting.common.vision.observation.target_projection import target_prior
from tube_sorting.common.recording.storage import atomic_json

ROOT = Path(__file__).resolve().parents[3]
ROWS = 'ABCDEFGHJK'
METHODS = {'single_4': (4,), 'single_3': (3,), 'dual_4_3': (4, 3)}
COLORS = {'single_4': (255, 180, 0), 'single_3': (255, 0, 220),
          'dual_4_3': (0, 220, 255)}
CONVENTION = ('Z=0 upper-surface centre of the internal wall cross between four slots; '
              'row/column boundaries 1..9; NOT an opening corner or tube top.')


def grid_point(geometry, box, row, column):
    """Average the four CAD centres around an internal wall cross."""
    if box not in (1, 2) or not 1 <= row <= 9 or not 1 <= column <= 9:
        raise ValueError('Box must be 1/2; internal boundary indices must be 1..9')
    slots = geometry['racks'][str(box)]['slots_m']
    points = [slots[f'{ROWS[r]}{c + 1}']
              for r in (row - 1, row) for c in (column - 1, column)]
    point = np.mean(points, axis=0)
    if abs(point[2]) > 1e-9:
        raise ValueError('Grid review requires the CAD upper surface at Z=0')
    return point


def project(points, transform, camera):
    """Use original colour intrinsics/distortion without image rectification."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if np.any(transform_points(transform, points)[:, 2] <= 0):
        raise ValueError('Review points project behind camera')
    return cv2.projectPoints(points, cv2.Rodrigues(transform[:3, :3])[0],
                             transform[:3, 3], np.asarray(camera['matrix']),
                             np.asarray(camera['distortion']))[0].reshape(-1, 2)


def planar_pose(points, pixels, camera):
    """Use identical centred IPPE + LM for each diagnostic point subset."""
    obj, img = np.asarray(points, float), np.asarray(pixels, float)
    if (obj.ndim != 2 or obj.shape[1] != 3 or img.shape != (len(obj), 2)
            or len(obj) < 4 or not np.isfinite(obj).all() or not np.isfinite(img).all()
            or np.linalg.matrix_rank(obj - obj.mean(axis=0), tol=1e-9) != 2
            or np.ptp(obj[:, 2]) > 1e-9):
        raise ValueError('Need at least four finite, noncollinear coplanar correspondences')
    origin = obj.mean(axis=0)
    local = obj - origin
    matrix, distortion = np.asarray(camera['matrix']), np.asarray(camera['distortion'])
    ok, rotations, translations, _ = cv2.solvePnPGeneric(
        local, img, matrix, distortion, flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    if ok:
        for rvec, tvec in zip(rotations, translations):
            rvec, tvec = cv2.solvePnPRefineLM(local, img, matrix, distortion,
                                           rvec.copy(), tvec.copy())
            transform = np.eye(4)
            transform[:3, :3] = cv2.Rodrigues(rvec)[0]
            transform[:3, 3] = tvec.ravel() - transform[:3, :3] @ origin
            if (not np.isfinite(transform).all()
                    or np.any(transform_points(transform, obj)[:, 2] <= 0)
                    or np.dot(transform[:3, 2], transform_points(transform, obj).mean(axis=0)) >= 0):
                continue
            rms = float(np.sqrt(np.mean(np.sum((project(obj, transform, camera) - img)**2, axis=1))))
            candidates.append((rms, transform))
    if not candidates:
        raise ValueError('No front-facing positive-depth planar PnP candidate')
    candidates.sort(key=lambda value: value[0])
    return candidates[0][1], {
        'fit_rms_px': candidates[0][0],
        'candidate_rms_px': [candidate[0] for candidate in candidates],
        'solver': 'centred IPPE + LM; lowest RMS front-facing solution',
        'diagnostic_only': True,
    }


def load_run(path):
    """Read hash-bound saved frames and actual feedback, without hardware imports."""
    path = Path(path).resolve()
    sample_path = path / 'observation/sample.json'
    sample = load_observation(sample_path)
    prior = target_prior(path / 'localization/box2_empty_slots.json')
    geometry_path = checked_reference(sample['geometry'], sample_path.parent)
    geometry = json.loads(geometry_path.read_text())
    frame_path = path / 'target_view/current/frame.json'
    frame = json.loads(frame_path.read_text())
    measured, _ = stationary_pair(frame['feedback'], frame['image_host_monotonic_s'])
    if not np.allclose(measured, rigid(frame['T_base_flange']), atol=1e-8):
        raise ValueError('Current actual feedback differs from saved transform')
    contexts = {}
    for name, record, record_path in [('observation', sample, sample_path),
                                      ('coarse', frame, frame_path)]:
        image_path = checked_reference(record['image'], record_path.parent)
        camera_path = checked_reference(record['camera'], record_path.parent)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f'Unreadable saved image: {image_path}')
        camera = normalize_camera(json.loads(camera_path.read_text()),
                                  image_size=(image.shape[1], image.shape[0]))
        if camera_signature(camera) != sample['camera_signature']:
            raise ValueError('Observation and coarse camera intrinsics differ')
        contexts[name] = dict(image=image, camera=camera,
                              image_ref=file_reference(image_path),
                              frame_ref=file_reference(record_path),
                              camera_ref=file_reference(camera_path))
    transfer = inverse(measured @ rigid(prior['T_flange_camera'])) @ (
        rigid(sample['T_base_flange']) @ rigid(prior['T_flange_camera']))
    return dict(path=path, geometry=geometry, sample=sample, contexts=contexts,
                transfer=transfer, geometry_ref=file_reference(geometry_path),
                prior_ref=file_reference(path / 'target_prior.json'))


def new_annotations(run):
    """Keep labels separate from immutable run images and production calibration."""
    return {'kind': 'grid_pnp_manual_annotations', 'schema_version': 1,
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'run_path': str(run['path']), 'pixel_coordinates': 'raw_color_pixels',
            'convention': CONVENTION, 'geometry': deepcopy(run['geometry_ref']),
            'target_prior': deepcopy(run['prior_ref']),
            'views': {name: {'image': deepcopy(ctx['image_ref']), 'frame': deepcopy(ctx['frame_ref']),
                             'camera': deepcopy(ctx['camera_ref']), 'points': []}
                      for name, ctx in run['contexts'].items()}}


def validate_annotations(record, run):
    """Reject changed inputs, duplicate identities and out-of-image labels."""
    expected = new_annotations(run)
    if (record.get('kind') != expected['kind'] or record.get('schema_version') != 1
            or record.get('pixel_coordinates') != 'raw_color_pixels'
            or record.get('convention') != CONVENTION):
        raise ValueError('Unsupported annotation schema/convention')
    for key in ('geometry', 'target_prior'):
        if record[key]['sha256'] != expected[key]['sha256']:
            raise ValueError(f'Annotation {key} source changed')
    for name, ctx in run['contexts'].items():
        view = record['views'][name]
        for key in ('image', 'frame', 'camera'):
            if view[key]['sha256'] != expected['views'][name][key]['sha256']:
                raise ValueError(f'Annotation {name}/{key} source changed')
        seen = set()
        for p in view['points']:
            indices = [p[k] for k in ('box', 'row', 'column')]
            if any(type(v) is not int for v in indices):
                raise ValueError('Grid indices must be integers')
            grid_point(run['geometry'], *indices)
            identity = tuple(indices)
            if identity in seen:
                raise ValueError('Duplicate grid point identity')
            seen.add(identity)
            uv = np.asarray(p['uv'], float)
            h, w = ctx['image'].shape[:2]
            if (uv.shape != (2,) or not np.isfinite(uv).all()
                    or not (0 <= uv[0] < w and 0 <= uv[1] < h)):
                raise ValueError('Annotation pixel outside original image')


def errors(predicted, actual):
    delta = predicted - actual
    norm = np.linalg.norm(delta, axis=1)
    return {'rms_px': float(np.sqrt(np.mean(norm**2))),
            'mean_px': float(norm.mean()), 'max_px': float(norm.max()),
            'mean_du_dv_px': delta.mean(axis=0).tolist(),
            'predicted_uv': predicted.tolist(), 'residual_du_dv_px': delta.tolist()}


def compare(run, annotations, output):
    """Evaluate marker-only fits on independent human grid labels in both views."""
    validate_annotations(annotations, run)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'annotations.json', annotations)
    _, _, metric = rack_model(run['geometry'], (4, 3))
    corners = run['sample']['rack_pose']['corners_px']
    poses, fits = {}, {}
    for method, ids in METHODS.items():
        poses[method], fits[method] = planar_pose(
            np.concatenate([metric[str(i)] for i in ids]),
            np.concatenate([corners[str(i)] for i in ids]),
            run['contexts']['observation']['camera'])
        fits[method]['T_observation_camera_rack'] = poses[method].tolist()
        fits[method]['per_marker_rms_px'] = {
            key: errors(project(points, poses[method], run['contexts']['observation']['camera']),
                        np.asarray(corners[key]))['rms_px'] for key, points in metric.items()}
    result = {'kind': 'offline_grid_pnp_comparison', 'motion_commands_sent': False,
              'annotations': file_reference(output / 'annotations.json'),
              'marker_fits': fits, 'views': {},
              'residual_definition': 'prediction minus manual label; +dv is downward',
              'limitations': ['Labels depend on correct slot identities and upper-surface wall centres.',
                             'Single marker planar pose can be ill-conditioned; low fitted RMS is not validation.',
                             'Grid pose is diagnostic; no handeye or CAD calibration is modified.']}
    rows = []
    panels = []
    for name, view in annotations['views'].items():
        ctx = run['contexts'][name]
        points = view['points']
        if not points:
            result['views'][name] = {'point_count': 0, 'status': 'not_annotated'}
            continue
        obj = np.asarray([grid_point(run['geometry'], p['box'], p['row'], p['column'])
                          for p in points])
        actual = np.asarray([p['uv'] for p in points], float)
        metrics = {}
        for method in METHODS:
            transform = poses[method] if name == 'observation' else run['transfer'] @ poses[method]
            predicted = project(obj, transform, ctx['camera'])
            metrics[method] = errors(predicted, actual)
            metrics[method]['T_camera_rack'] = transform.tolist()
            overlay = ctx['image'].copy()
            for index, (p, measured, projected) in enumerate(zip(points, actual, predicted)):
                a, b = tuple(np.rint(measured).astype(int)), tuple(np.rint(projected).astype(int))
                cv2.circle(overlay, a, 4, (0, 255, 0), 1)
                cv2.drawMarker(overlay, b, COLORS[method], cv2.MARKER_CROSS, 10, 1)
                cv2.line(overlay, a, b, COLORS[method], 1)
                cv2.putText(overlay, str(index + 1), a, cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 255, 0), 1)
                rows.append([name, method, index + 1, p['box'], p['row'], p['column'],
                             *measured, *projected, *(projected - measured)])
            cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 42), (0, 0, 0), -1)
            cv2.putText(overlay, f'{name} {method} RMS={metrics[method]["rms_px"]:.2f}px',
                        (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .48, COLORS[method], 1)
            cv2.putText(overlay, 'green=manual; cross=prediction; line=residual', (8, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
            if not cv2.imwrite(str(output / f'{name}_{method}.png'), overlay):
                raise OSError('Could not write comparison overlay')
            panels.append(overlay)
        grid = {'status': 'need_at_least_8_distributed_points', 'point_count': len(points)}
        if len(points) >= 8:
            try:
                grid_pose, grid_fit = planar_pose(obj, actual, ctx['camera'])
                loo = np.asarray([project(obj[i:i+1], planar_pose(
                    np.delete(obj, i, axis=0), np.delete(actual, i, axis=0), ctx['camera'])[0],
                    ctx['camera'])[0] for i in range(len(obj))])
                grid = dict(status='diagnostic_fit', **grid_fit,
                            T_camera_rack=grid_pose.tolist(),
                            leave_one_out=errors(loo, actual),
                            rack_xy_span_m=np.ptp(obj[:, :2], axis=0).tolist())
            except ValueError as exc:
                grid = {'status': 'grid_fit_unavailable', 'reason': str(exc)}
        result['views'][name] = {'point_count': len(points), 'methods': metrics, 'grid_pose': grid}
    if not rows:
        raise ValueError('Annotate at least one known grid cross before comparison')
    obs_grid = result['views'].get('observation', {}).get('grid_pose', {})
    coarse_grid = result['views'].get('coarse', {}).get('grid_pose', {})
    if obs_grid.get('status') == coarse_grid.get('status') == 'diagnostic_fit':
        transferred_grid = run['transfer'] @ np.asarray(obs_grid['T_camera_rack'])
        coarse_points = annotations['views']['coarse']['points']
        obj = [grid_point(run['geometry'], p['box'], p['row'], p['column']) for p in coarse_points]
        actual = np.asarray([p['uv'] for p in coarse_points])
        position, angle = pose_distance(transferred_grid, np.asarray(coarse_grid['T_camera_rack']))
        result['grid_cross_pose_check'] = {
            'meaning': 'Observation grid-only PnP transferred using saved flange/handeye, evaluated on coarse labels.',
            'coarse_residuals': errors(project(obj, transferred_grid, run['contexts']['coarse']['camera']), actual),
            'difference_from_direct_coarse_grid_pose_m': position,
            'difference_from_direct_coarse_grid_pose_rad': angle,
            'T_coarse_camera_rack_from_observation_grid': transferred_grid.tolist(),
            'caution': 'Depends on label/CAD accuracy; does not uniquely diagnose handeye.'}
    atomic_json(output / 'summary.json', result)
    with (output / 'point_errors.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['view', 'method', 'point', 'box', 'row_boundary', 'column_boundary',
                         'manual_u', 'manual_v', 'predicted_u', 'predicted_v', 'du', 'dv'])
        writer.writerows(rows)
    if panels:
        sheet = np.vstack([np.hstack(panels[i:i+3]) for i in range(0, len(panels), 3)])
        cv2.imwrite(str(output / 'comparison.png'), sheet)
    lines = ['# Saved-image grid / PnP review', '',
             'No hardware connection or commands. Residual = prediction − manual label; +dv = down.', '',
             '| View | Method | Points | RMS px | Mean du px | Mean dv px | Max px |',
             '|---|---|---:|---:|---:|---:|---:|']
    for name, view in result['views'].items():
        for method, metric in view.get('methods', {}).items():
            du, dv = metric['mean_du_dv_px']
            lines.append(f'| {name} | {method} | {view["point_count"]} | '
                         f'{metric["rms_px"]:.3f} | {du:.3f} | {dv:.3f} | {metric["max_px"]:.3f} |')
    if 'grid_cross_pose_check' in result:
        check = result['grid_cross_pose_check']
        lines += ['', f'Grid-only observation-to-coarse transfer: RMS '
                  f'{check["coarse_residuals"]["rms_px"]:.3f} px; '
                  f'direct grid pose difference {check["difference_from_direct_coarse_grid_pose_m"]*1000:.3f} mm, '
                  f'{np.rad2deg(check["difference_from_direct_coarse_grid_pose_rad"]):.3f} deg.']
    lines += ['', 'Interpretation: compare observation grid residuals first, then coarse residuals. '
              'Coarse predictions use each observation PnP plus the same recorded flange/handeye transfer. '
              'An observation-to-coarse increase alone does not uniquely identify handeye error.', '',
              'Grid fit uses labels directly; its fitted RMS is not independent validation. '
              'Leave-one-out residuals are provided with >=8 noncollinear points. '
              'Point numbering follows annotations.json / point_errors.csv.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    return result


def resolve_run(value):
    path = Path(value)
    if path.is_dir():
        return path.resolve()
    matches = sorted((p for base in ('visual_servo', 'runs')
                      for p in (ROOT / 'output' / base / 'slot_approach').glob(
                          f'*_box2_{value.upper()}_coarse_projection_execute')), key=lambda p: p.name)
    if not matches:
        raise ValueError(f'No saved coarse-only run for {value}; pass its directory')
    return matches[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', default='H2', help='Slot (latest saved coarse-only run) or run directory')
    parser.add_argument('--annotations', type=Path, help='Resume GUI labels or recompute with --headless')
    parser.add_argument('--headless', action='store_true', help='Recompute saved annotations without GUI')
    parser.add_argument('--prepare-only', action='store_true', help='Write empty session without opening GUI')
    args = parser.parse_args()
    run = load_run(resolve_run(args.run))
    annotations = (json.loads(args.annotations.read_text()) if args.annotations else new_annotations(run))
    validate_annotations(annotations, run)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = ROOT / 'experiments/tests/grid_pnp_review' / f'{stamp}_{run["path"].name}'
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'annotations.json', annotations)
    print(f'Saved source: {run["path"]}\nReview session: {output}', flush=True)
    if args.prepare_only:
        return 0
    if args.headless:
        compare(run, annotations, output / 'comparison_001')
    else:
        from tube_sorting.visual_servo.interface.grid_pnp_review import launch
        launch(run, annotations, output)
    return 0
