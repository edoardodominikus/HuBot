from .single_arm_pick_place import run

if __name__ == "__main__":
    if not run(dual=True)["success"]:
        raise SystemExit(1)
