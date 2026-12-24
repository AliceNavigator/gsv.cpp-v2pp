import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.environ.get("GSV_REPO_ROOT", _HERE)
_GSV_DIR = os.path.join(_REPO_ROOT, "GPT_SoVITS")

_text_mods = {}

import re as _re

_LATIN_RE = _re.compile(r"[A-Za-z]")

_CJK_RE = _re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufafa\uac00-\ud7af]")

_LOCAL_NLTK = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), ".nltk_data")
if os.path.isdir(_LOCAL_NLTK):
    os.environ["NLTK_DATA"] = _LOCAL_NLTK

def _ensure_repo():

    if _text_mods:
        return _text_mods

    for _k in ("GSV_G2PW_MODEL", "GSV_BERT_DIR", "NLTK_DATA"):
        if os.environ.get(_k):
            os.environ[_k] = os.path.abspath(os.environ[_k])
    if not os.path.isdir(_GSV_DIR):
        raise RuntimeError("找不到 repo (%s); 用 GSV_REPO_ROOT 指定" % _GENV_ROOT_HINT)

    os.environ.setdefault("bert_path", _default_bert_dir())

    if not os.environ.get("GSV_G2PW_MODEL"):
        for cand in (os.path.join(os.path.dirname(_HERE), "models", "frontend", "g2pw"),
                     os.path.join(os.path.dirname(_HERE), "models", "G2PWModel")):
            if os.path.isdir(cand):
                os.environ["GSV_G2PW_MODEL"] = cand
                break
    os.environ.setdefault("version", "v2")
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    if _GSV_DIR not in sys.path:
        sys.path.insert(0, _GSV_DIR)
    prev = os.getcwd()
    try:

        os.chdir(_REPO_ROOT)

        try:
            import g2pk2 as _g2pk2

            def _check_mecab(self):
                return None

            def _get_mecab(self):
                import mecab
                return mecab.MeCab()

            _g2pk2.G2p.check_mecab = _check_mecab
            _g2pk2.G2p.get_mecab = _get_mecab
        except Exception:
            pass
        import text
        from text import cleaned_text_to_sequence
        from text.cleaner import clean_text
        from text.symbols2 import symbols
        import text.chinese2

        _text_mods.update({
            "clean_text": clean_text,
            "to_seq": cleaned_text_to_sequence,
            "symbols": symbols,
            "text": text,
        })
    finally:
        os.chdir(prev)
    return _text_mods

_GENV_ROOT_HINT = _REPO_ROOT

def _default_bert_dir():
    if os.environ.get("GSV_BERT_DIR"):
        return os.environ["GSV_BERT_DIR"]
    data = os.environ.get("GSV_FRONTEND_DATA")
    if data:
        cand = os.path.join(data, "bert_tokenizer")
        if os.path.isdir(cand):
            return cand
    for cand in (os.path.join(os.path.dirname(_HERE), "models", "frontend", "bert_tokenizer"),
                 os.path.join(os.path.dirname(_HERE), "models", "chinese-roberta-wwm-ext-large")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(os.path.dirname(_HERE), "models", "chinese-roberta-wwm-ext-large")

class Frontend:

    def __init__(self, language="zh", bert_path=None, tokenizer=None):
        _ensure_repo()
        self.language = language
        self.bert_path = bert_path or _default_bert_dir()
        self._tok = tokenizer

    def _tokenizer(self):
        if self._tok is None:

            from gsv_bert_tokenizer import BertWordPieceTokenizer
            self._tok = BertWordPieceTokenizer(os.path.join(self.bert_path, "vocab.txt"))
        return self._tok

    def __call__(self, text, language=None):

        lang = language or self.language
        mods = _text_mods

        if lang in ("auto", "auto_yue") or self._needs_auto(text, lang):
            return self._auto(text, yue=(lang == "auto_yue"))
        phones, word2ph, norm_text = self._one(text, lang)
        phone_ids = mods["to_seq"](phones, os.environ.get("version", "v2"))
        ids = self._bert_ids_for(lang, norm_text, word2ph)
        return phone_ids, word2ph, ids, []

    @staticmethod
    def _needs_auto(text, lang):

        base = lang.replace("all_", "")
        if base not in ("zh", "en", "ja", "yue", "ko"):
            return False
        has_latin = bool(_LATIN_RE.search(text))
        has_cjk = bool(_CJK_RE.search(text))
        if base == "en":
            return has_cjk
        return has_latin

    def _bert_ids_for(self, lang, norm_text, word2ph):

        if lang.replace("all_", "") != "zh":
            return []
        ids = self._bert_ids(norm_text)
        self._check(norm_text, word2ph, ids)
        return ids

    def _auto(self, text, yue=False):

        from text.LangSegmenter import LangSegmenter
        segs = [(tmp["lang"], tmp["text"]) for tmp in LangSegmenter.getTexts(text)]
        all_ids, all_w2p, norm_parts = [], [], []
        bert_segs = []
        for l, t in segs:

            lang = l if l in ("zh", "en", "ja", "ko", "yue") else "zh"
            if yue and lang == "zh":
                lang = "yue"
            phones, word2ph, norm_text = self._one(t, lang)
            start = len(all_ids)
            all_ids += _text_mods["to_seq"](phones, os.environ.get("version", "v2"))
            all_w2p += word2ph
            norm_parts.append(norm_text)
            if lang == "zh":
                try:
                    ids = self._bert_ids(norm_text)
                    self._check(norm_text, word2ph, ids)
                    bert_segs.append({"ids": ids, "w2p": word2ph, "start": start})
                except ValueError as e:
                    print("[frontend] warning: BERT 段跳过 (%s)" % e, file=sys.stderr)
        return all_ids, all_w2p, [], bert_segs

    def _one(self, text, lang):
        mods = _text_mods
        lang = lang.replace("all_", "")
        phones, word2ph, norm_text = mods["clean_text"](text, lang, os.environ.get("version", "v2"))
        if word2ph is None:
            word2ph = [1] * len(phones)
        return phones, word2ph, norm_text

    def _bert_ids(self, norm_text):

        tok = self._tokenizer()
        ids = tok.convert_tokens_to_ids(["[CLS]"] + tok.tokenize(norm_text) + ["[SEP]"])
        return list(ids)

    @staticmethod
    def _check(norm_text, word2ph, ids):

        n_tok = len(ids) - 2
        if n_tok != len(word2ph):
            raise ValueError(
                "BERT token 数 (%d, 去 CLS/SEP 后) 与字数 (%d) 不一致; "
                "norm_text 里可能含未逐字对应的片段 (ASCII/数字), "
                "repo 的 get_bert_feature 同样会在这里 assert 失败" % (n_tok, len(word2ph)))
