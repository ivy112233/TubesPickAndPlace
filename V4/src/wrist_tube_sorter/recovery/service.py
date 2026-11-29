"""Stop the active attempt; never infer a safe automatic return to source."""


def end_attempt(hardware, context, error):
    try:
        context.recorder.failure(error, context.phase)
    finally:
        # A hold is distinct from a recovery trajectory; hardware decides
        # whether current feedback permits issuing it.
        try:
            hardware.hold()
        except Exception as hold_error:
            context.recorder.failure(hold_error, "HOLD")
