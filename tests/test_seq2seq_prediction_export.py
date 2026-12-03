from scripts.export_seq2seq_predictions_jsonl import decode_tokens, member_tokens


def test_member_token_parsing_deduplicates_and_ignores_special_tokens() -> None:
    assert member_tokens("m3 <unk> m7 m3 </s>") == ["m3", "m7"]


def test_member_token_decoding_uses_original_author_ids() -> None:
    assert decode_tokens(["m3", "m7"], {3: "author-a", 7: "author-b"}) == [
        "author-a",
        "author-b",
    ]
