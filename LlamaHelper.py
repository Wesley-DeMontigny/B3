from llama_cpp import Llama

_models = {}

def get_model(model_path:str = "", chat_format:str = "llama-3", n_threads:int = 4) -> Llama:
    global _models
    model_key = (model_path, chat_format, n_threads)
    if model_key not in _models:
        _models[model_key] = Llama(
            model_path=model_path,
            n_threads=n_threads,
            chat_format = chat_format,
            logits_all=True,
            n_ctx = 2048 
        )
    return _models[model_key]
