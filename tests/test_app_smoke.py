import importlib
import sys
import types
import unittest
from unittest.mock import patch


class _SessionState(dict):
    def __getattr__(self, name):
        return self[name]

    def __setattr__(self, name, value):
        self[name] = value


class _Context:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def _streamlit_stub():
    module = types.ModuleType("streamlit")
    module.session_state = _SessionState()
    module.column_config = types.SimpleNamespace(NumberColumn=lambda *args, **kwargs: None)

    no_result = {
        "set_page_config",
        "markdown",
        "title",
        "caption",
        "text_input",
        "divider",
        "subheader",
        "write",
        "dataframe",
        "download_button",
        "metric",
        "code",
        "error",
    }
    for name in no_result:
        setattr(module, name, lambda *args, **kwargs: None)

    module.button = lambda *args, **kwargs: False
    module.rerun = lambda: None
    module.stop = lambda: (_ for _ in ()).throw(RuntimeError("Unexpected st.stop()"))
    module.expander = lambda *args, **kwargs: _Context()
    module.columns = lambda spec, **kwargs: [
        _Context() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    module.tabs = lambda labels: [_Context() for _ in labels]
    module.selectbox = lambda label, options, **kwargs: list(options)[0]
    module.number_input = lambda *args, **kwargs: args[3]
    module.data_editor = lambda data, **kwargs: data
    return module


class AppSmokeTest(unittest.TestCase):
    def test_main_renders_with_default_input(self):
        stub = _streamlit_stub()
        with patch.dict(sys.modules, {"streamlit": stub}):
            sys.modules.pop("app", None)
            app = importlib.import_module("app")
            app.main()
            sys.modules.pop("app", None)


if __name__ == "__main__":
    unittest.main()
