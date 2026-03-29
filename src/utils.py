import os


def get_project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def get_data_dir():
    return os.path.join(get_project_root(), "data")


def get_models_dir():
    model_dir = os.path.join(get_project_root(), "models")
    os.makedirs(model_dir, exist_ok=True)
    return model_dir


def get_data_file(filename):
    return os.path.join(get_data_dir(), filename)


def get_raw_data_file(filename):
    return os.path.join(get_data_dir(), "raw", filename)


def get_model_file(filename):
    return os.path.join(get_models_dir(), filename)
