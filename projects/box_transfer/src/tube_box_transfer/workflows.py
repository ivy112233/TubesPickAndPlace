from .skills import ArmState, TableTarget, TransferSkills


def fixture_to_table(
    skills: TransferSkills, start: ArmState, fixture_id: str, target: TableTarget
) -> ArmState:
    if start.holding != "empty":
        raise ValueError("Expected empty gripper before pickup")
    held = skills.pick_from_fixture(start, fixture_id)
    if held.holding != "held":
        raise RuntimeError("Fixture pickup unconfirmed")
    return skills.place_on_table(held, target)


def table_to_fixture(
    skills: TransferSkills, start: ArmState, box_id: str, fixture_id: str
) -> ArmState:
    if start.holding != "empty":
        raise ValueError("Expected empty gripper before pickup")
    held = skills.pick_from_table(start, box_id)
    if held.holding != "held":
        raise RuntimeError("Table pickup unconfirmed")
    return skills.place_in_fixture(held, fixture_id)
