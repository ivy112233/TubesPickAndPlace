"""Cartesian distance profiles independent of travel direction."""

def descent_distance(t_s, distance_m, speed_m_s, acceleration_s):
    """Short smooth velocity ramps and a constant-speed middle section."""
    ramp = min(acceleration_s, distance_m/speed_m_s)
    duration = distance_m/speed_m_s+ramp
    t_s = min(max(0., t_s), duration)

    def accelerating(t):
        u = t/ramp
        return speed_m_s*ramp*(u**3-.5*u**4)

    if t_s <= ramp:
        return accelerating(t_s)
    if t_s >= duration-ramp:
        return distance_m-accelerating(duration-t_s)
    return speed_m_s*(t_s-.5*ramp)



def s_curve_distance(t_s, distance_m, speed_m_s, acceleration_s):
    """Symmetric jerk-limited S curve with triangular acceleration ramps.

    Seven-phase form with zero constant-acceleration plateaus. Cruise speed
    and total ramp time match the existing smooth-velocity trajectory.
    """
    ramp = min(acceleration_s, distance_m/speed_m_s)
    half = ramp/2
    cruise = max(0., distance_m/speed_m_s-ramp)
    jerk = speed_m_s/(half*half)
    durations = (half, 0., half, cruise, half, 0., half)
    jerks = (jerk, 0., -jerk, 0., -jerk, 0., jerk)
    remaining = min(max(0., t_s), sum(durations))
    position = velocity = acceleration = 0.
    for duration, j in zip(durations, jerks):
        dt = min(remaining, duration)
        position += velocity*dt + acceleration*dt*dt/2 + j*dt**3/6
        velocity += acceleration*dt + j*dt*dt/2
        acceleration += j*dt
        remaining -= dt
        if remaining <= 0:
            break
    return min(distance_m, max(0., position))
