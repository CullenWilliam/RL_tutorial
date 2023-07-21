"""Simple English notes for `autonomous_driving_decision/utils/config.py`."""
from pathlib import Path


def load_config(path):
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(text)
    except Exception:
        cfg = {}
        stack = [cfg]
        indents = [0]
        for raw in text.splitlines():
            if not raw.strip() or raw.strip().startswith("#"):
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            key, value = raw.strip().split(":", 1)
            while indent < indents[-1]:
                stack.pop()
                indents.pop()
            if value.strip() == "":
                node = {}
                stack[-1][key] = node
                stack.append(node)
                indents.append(indent + 2)
            else:
                val = value.strip()
                if val.startswith("["):
                    val = [int(x.strip()) for x in val.strip("[]").split(",") if x.strip()]
                elif val.lower() in ("true", "false"):
                    val = val.lower() == "true"
                else:
                    try:
                        val = int(val)
                    except ValueError:
                        try:
                            val = float(val)
                        except ValueError:
                            val = val.strip('"')
                stack[-1][key] = val
        return cfg
