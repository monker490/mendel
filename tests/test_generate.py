from mendel.generate import banned_non_latin_token_ids, trim_completion_ids, with_eos


class FakeTokenizer:
    def __init__(self) -> None:
        self._pieces = ["the", " vase", "神话", "hello"]

    def __len__(self) -> int:
        return len(self._pieces)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._pieces[ids[0]]

    def convert_ids_to_tokens(self, token_id: int | list[int]) -> str | list[str]:
        if isinstance(token_id, list):
            return [self._pieces[item] for item in token_id]
        return self._pieces[token_id]

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens)


def test_banned_tokens_include_chinese_pieces() -> None:
    banned = banned_non_latin_token_ids(FakeTokenizer())
    assert banned == [2]


def test_with_eos_appends_missing_end_token() -> None:
    assert with_eos([4, 5], 2) == [4, 5, 2]
    assert with_eos([4, 5, 2], 2) == [4, 5, 2]
    assert with_eos([], 2) == [2]


def test_trim_completion_ids_stops_at_eos_and_pad() -> None:
    assert trim_completion_ids([4, 5, 2, 0, 0], eos_id=2, pad_id=0) == [4, 5, 2]
    assert trim_completion_ids([4, 5, 0, 0], eos_id=2, pad_id=0) == [4, 5]
    assert trim_completion_ids([4, 5], eos_id=2, pad_id=0) == [4, 5]
    assert trim_completion_ids([4, 5, 2, 2], eos_id=2, pad_id=2) == [4, 5, 2]
