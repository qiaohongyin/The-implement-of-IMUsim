from omegaconf import DictConfig
from typing import Any

## config文件进行选择，
##input_choice  手动在选项中进行选择
def input_choice(node: dict, name: str) -> Any:
    choices = node["choice"]
    current_value = node.get("value", None)
    if current_value is None:
        print(f"Please choose a value for '{name}':")
        for i, option in enumerate(choices):
            print(f"  {i + 1}. {option}")
        while True:
            try:
                choice_idx = int(input("Enter the number of your choice: ")) - 1
                if 0 <= choice_idx < len(choices):
                    print(f"Selected '{choices[choice_idx]}' for '{name}'")
                    return choices[choice_idx]
                else:
                    print("Invalid choice, try again.")
            except ValueError:
                print("Invalid input, please enter a number.")
    else:
        assert current_value in choices, f"Invalid value '{current_value}' for '{name}', must be one of {choices}"
        return current_value

## 手动输入实数
def input_range(node: dict, name: str) -> Any:
    ranges = node["range"]
    current_value = node.get("value", None)
    if current_value is None:
        assert len(ranges) == 2, "Range must have two values: min and max"
        min_value, max_value = ranges[0], ranges[1]
        print(f"Please choose a value for '{name}' between {min_value} and {max_value}:")
        while True:
            try:
                value = float(input(f"Enter a value for '{name}': "))
                if min_value <= value <= max_value:
                    print(f"Selected '{value}' for '{name}'")
                    return value
                else:
                    print("Invalid value, try again.")
            except ValueError:
                print("Invalid input, please enter a number.")
    else:
        assert ranges[0] <= current_value <= ranges[1], f"Invalid value '{current_value}' for '{name}', must be between {ranges[0]} and {ranges[1]}"
        return current_value


## 遍历config文件 ，查找是choice还是range
def resolve_config(node: Any, prefix: str | None = None) -> None:
    if not isinstance(node, DictConfig):
        return
    
    for key, value in node.items():
        sub_prefix = f"{prefix}.{key}" if prefix else key
        if isinstance(value, DictConfig) and "value" in value:
            if "choice" in value:
                node[key] = input_choice(value, sub_prefix)
            elif "range" in value:
                node[key] = input_range(value, sub_prefix)
        else:
            resolve_config(value, sub_prefix)
