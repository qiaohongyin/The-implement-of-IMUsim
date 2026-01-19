from wandb import Api
from wandb.sdk.wandb_run import Run
from wandb.sdk.wandb_config import Config
from typing import Optional
import os


os.environ["WANDB_SILENT"] = "true"
ENTITY = "appykno"
PROJECT = "virtual-imu"


def get_runs(filters: dict[str, str]) -> list[Run]:
    api = Api()
    runs = api.runs(path=f"{ENTITY}/{PROJECT}", filters=filters)
    return runs


def commit_update(runs: list[Run]) -> None:
    for run in runs:
        run.update()


def replace_tags(runs: list[Run], tag_map: dict[str, str]) -> None:
    for run in runs:
        tags: Optional[tuple] = run.tags
        if tags is None:
            continue

        new_tags = [tag_map[tag] if tag in tag_map else tag for tag in tags]
        run.tags = new_tags


def replace_config_key(runs: list[Run], key_map: dict[str, str]) -> None:
    for old_key, new_key in key_map.items():
        key_list = old_key.split(".")
        for run in runs:
            config: Config = run.config

            if not check_is_key_in_config(config, old_key):
                print(f"Run {run.id} does not have key {old_key} in its config.")
                continue
            
            if "." in old_key and old_key in config:
                removed = config._items.pop(old_key)
                assign_value_by_dotkey(config, new_key, removed)

            current = config
            for k in key_list[:-1]:
                if not isinstance(current, dict) or k not in current:
                    break
                current = current[k]
            
            if isinstance(current, dict) and key_list[-1] in current:
                removed = current.pop(key_list[-1])
                assign_value_by_dotkey(config, new_key, removed)

            # remove empty dictionaries
            for k in reversed(key_list):
                if not isinstance(current, dict) or k not in current:
                    break
                if not current[k]:
                    current.pop(k)
                current = current[k]

def assign_value_by_dotkey(config: Config, key: str, value: str) -> None:
    key_list = key.split(".")
    current = config

    if len(key_list) > 1:
        for k in key_list[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
    
    current[key_list[-1]] = value


def check_is_key_in_config(config: Config, key: str) -> bool:
    key_list = key.split(".")
    current = config

    for k in key_list:
        if not isinstance(current, dict) or k not in current:
            return False
        current = current[k]
    
    return True


def replace_config_values(runs: list[Run], new_config: dict[str, str]) -> None:
    for run in runs:
        config: Config = run.config
        for key, value in new_config.items():
            if not check_is_key_in_config(config, key):
                print(f"Run {run.id} does not have key {key} in its config.")
            else:
                assign_value_by_dotkey(config, key, value)


def main() -> None:
    runs = get_runs({"config.model.name": "DCLSA"})
    
    # tag_map = {
    #     "DCLSA": "DCLSA-fc",
    # }
    # config_map = {
    #     "model.name": "DCLSA-fc",
    # }

    # replace_tags(runs, tag_map)
    # set_config_values(runs, config_map)

    key_map = {
        # "dataset.split.train": "dataset.split.subjects.train",
        # "dataset.split.val": "dataset.split.subjects.val",
        # "dataset.split.test": "dataset.split.subjects.test",
        "debug_params.dataset.split.train": "debug_params.dataset.split.subjects.train",
        "debug_params.dataset.split.val": "debug_params.dataset.split.subjects.val",
        "debug_params.dataset.split.test": "debug_params.dataset.split.subjects.test",
    }
    replace_config_key(runs, key_map)

    # print(runs[0].config["debug_params"])
    # return
    commit_update(runs)


if __name__ == "__main__":
    main()