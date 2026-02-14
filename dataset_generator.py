import pandas as pd
import numpy as np
import random
import string


def generate_general_dataset(rows=100, schema=None):
    """
    Generate a synthetic dataset based on a user-defined schema.
    """

    # Safety guard
    if schema is None:
        schema = []

    np.random.seed(42)
    random.seed(42)

    data = {}

    for col in schema:

        col_name = col.get("name", f"col_{random.randint(1,1000)}")
        col_type = col.get("type", "numeric")

        if col_type == "id":
            data[col_name] = [f"{col_name}_{i:04d}" for i in range(rows)]

        elif col_type == "numeric":
            min_val = col.get("min", 0)
            max_val = col.get("max", 100)
            data[col_name] = np.random.randint(min_val, max_val + 1, size=rows)

        elif col_type == "categorical":
            choices = col.get("choices", ["A", "B", "C"])
            data[col_name] = np.random.choice(choices, size=rows)

        elif col_type == "date":
            start = pd.to_datetime(col.get("start", "2020-01-01"))
            end = pd.to_datetime(col.get("end", "2023-01-01"))

            data[col_name] = start + pd.to_timedelta(
                np.random.randint(0, (end - start).days + 1, size=rows),
                unit="d"
            )

        elif col_type == "text":
            length = col.get("length", 8)
            data[col_name] = [
                ''.join(random.choices(string.ascii_letters + string.digits, k=length))
                for _ in range(rows)
            ]

        else:
            # fallback numeric
            data[col_name] = np.random.randint(0, 100, size=rows)

    df = pd.DataFrame(data)
    return df
