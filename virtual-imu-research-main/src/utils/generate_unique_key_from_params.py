import json
import hashlib



def generate_unique_key_from_params(params: dict) -> str:
    """Generate a unique key from the parameters.

    Args:
        params (dict): The parameters to generate a unique key from.

    Returns:
        str: The unique key.
    """

    try:
        params_normalized = json.dumps(params, sort_keys=True, ensure_ascii=False)
    except TypeError as e:
        raise ValueError("The parameters contain non-serializable objects.") from e
    
    hash_object = hashlib.sha256(params_normalized.encode('utf-8'))
    return hash_object.hexdigest()


class UniqueKeyGenerator:
    def __init__(self, params: dict):
        self.params = params

    def __call__(self, max_length: int) -> str:
        return generate_unique_key_from_params(self.params)[:max_length]