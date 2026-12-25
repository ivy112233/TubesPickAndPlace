"""V6.3 symmetric slider travel. The SDK width and force feedback are in m, N."""

# model total slide (mm) = ZERO_MM + GAIN * SDK width (mm).
# Nominal only. No post-installation zero or span measurement is available.
ZERO_MM = 0.
GAIN = 1.
FREE_GAP_OFFSET_MM = .776021638


def motor_m(slide_mm):
    """Quantize once at the driver's 1 micrometre resolution."""
    return round(float((slide_mm - ZERO_MM) / GAIN) * .001, 6)


OPEN_M = motor_m(4.4)   # both entry and withdrawal
MIN_M = motor_m(2.9)    # act120: 3.0 + 0.10 * tanh(raw[2])
R3I_TRIM_MIN_M = motor_m(2.5)  # Static force regulation after the initial close.
MAX_M = motor_m(3.1)
HELD_M = motor_m(3.40)  # simulated loaded travel, about 3.38-3.43 mm, not a command
