# Benchmarks

Latest: **2026-12-27T11:25:54Z** — commit `8e5dcff`

## hoosh

| Benchmark | Baseline (`5a372de`) | Previous (`89cb697`) | Current (`8e5dcff`) |
|-----------|------|------|------|
| `route_select_20_providers` | 417 ns | 413 ns | 925 ns +122% |
| `route_round_robin_10` | 71 ns | 76 ns +7% | 178 ns +151% |
| `pool_reserve_commit` | 25 ns | 26 ns +4% | 58 ns +132% |
| `pool_available` | 3 ns | 3 ns | 7 ns +133% |
| `cache_get_hit` | 52 ns | 54 ns +4% | 121 ns +133% |
| `cache_get_miss` | 38 ns | 40 ns +5% | 88 ns +132% |
| `cache_insert` | 93 ns | 97 ns +4% | 212 ns +128% |
| `cache_insert_full` | 655 ns | 729 ns +11% | 1.57 us +140% |
| `route_matches_model` | 16 ns | 17 ns +6% | 36 ns +125% |
| `estimate_tokens_per_provider` | 5 ns | 6 ns +20% | 15 ns +200% |
| `dlp_scan_clean_prompt` | 923 ns | 967 ns +5% | 2.72 us +195% |
| `mcp_tools_list` | 1.65 us | 1.79 us +8% | 4.74 us +187% |
| `mcp_tools_call` | 2.59 us | 2.81 us +9% | 7.92 us +206% |
| `mcp_szal_math_eval` | 5.12 us | 5.46 us +7% | 11.94 us +133% |
| `batch_split_4` | 610 ns | 670 ns +10% | 1.82 us +199% |
| `latency_bucket_find` | 34 ns | 37 ns +9% | 103 ns +203% |
| `work_queue_push_pop` | 110 ns | 119 ns +8% | 193 ns +75% |
| `cli_parse_serve` | 1.46 us | 1.27 us **-13%** | 2.96 us +102% |
| `auth_verify_token` | 55 ns | 62 ns +13% | 133 ns +142% |
| `auth_verify_wrong_late` | 56 ns | 61 ns +9% | 134 ns +139% |
| `auth_verify_wrong_early` | 56 ns | 61 ns +9% | 134 ns +139% |
| `rate_limit_check` | 48 ns | 50 ns +4% | 80 ns +67% |
| `cost_record_known_model` | 109 ns | 109 ns | 239 ns +119% |
| `cost_record_local_free` | 57 ns | 59 ns +4% | 113 ns +98% |
| `cost_record_live_catalog` | 367 ns | 351 ns **-4%** | 772 ns +110% |
| `metadata_lookup_live_catalog` | 241 ns | 259 ns +7% | 509 ns +111% |
| `catalog_body_build_200` | 775.36 us | 830.66 us +7% | 1.89 ms +144% |
| `catalog_body_held_200` | 5 ns | 5 ns | 12 ns +140% |
| `models_list_200_arena` | 135.85 us | 150.18 us +11% | 353.72 us +160% |
| `recommend_200` | 433.23 us | 470.18 us +9% | 1.10 ms +155% |
| `ollama_effort` | 549 ns | 594 ns +8% | 1.45 us +164% |
| `audit_record_sign` | 2.25 us | 3.20 us +42% | 6.25 us +177% |
| `event_publish_ring` | 175 ns | 180 ns | 359 ns +105% |
| `event_completed_ring` | 502 ns | 527 ns +5% | 1.19 us +137% |
| `provider_err_set_utf8_511b` | 2.71 us | 2.89 us +6% | 7.21 us +166% |
| `trace_begin_child` | 407 ns | 423 ns +4% | 1.20 us +195% |
| `cache_key_arena` | 584 ns | 633 ns +8% | 1.36 us +133% |
| `chat_body_arena` | 1.84 us | 2.01 us +9% | 4.48 us +143% |
| `provider_body_arena` | 1.14 us | 1.24 us +8% | 3.12 us +173% |
| `anthropic_body_tool_call_4k` | 35.10 us | 38.63 us +10% | 88.48 us +152% |
| `gemini_body_tool_call_4k` | 35.70 us | 39.04 us +9% | 89.94 us +152% |
| `responses_body_tool_call_4k` | 40.79 us | 45.06 us +10% | 100.38 us +146% |
| `toolsig_keep_and_return_20k` | 7.00 us | 7.64 us +9% | 16.83 us +140% |
| `images_none_4k` | 3.42 us | 3.80 us +11% | 9.65 us +182% |
| `image_1mb_to_anthropic` | 2.42 ms | 2.35 ms | 7.54 ms +211% |
| `thinking_back_renamed` | 2.14 us | 2.32 us +9% | 5.83 us +173% |
| `thinking_back_none` | 433 ns | 472 ns +9% | 1.10 us +154% |
| `anthropic_body_cached_4k` | 35.52 us | 38.98 us +10% | 88.64 us +150% |
| `splice_args_4k` | 13.79 us | 16.55 us +20% | 35.25 us +156% |
| `sse_chunk_send` | 679 ns | 992 ns +46% | 1.59 us +134% |
| `http_request_head` | 483 ns | 734 ns +52% | 1.27 us +163% |
| `stream_line_openai` | 3.25 us | 3.77 us +16% | 8.81 us +171% |
| `stream_line_anthropic` | 1.90 us | 2.38 us +25% | 5.15 us +171% |
| `stream_line_responses` | 1.70 us | 2.73 us +60% | 4.58 us +169% |
| `tentib_reply_8tok` | 59.37 us | 106.60 us +80% | 142.77 us +140% |
| `tentib_reply_22tok` | 153.11 us | 171.46 us +12% | 378.33 us +147% |
| `tentib_reply_22tok_sampled` | 359.58 us | 405.41 us +13% | 855.14 us +138% |
| `tentib_pick_temperature` | 5.22 us | 5.85 us +12% | 11.56 us +122% |
| `tentib_pick_top_p` | 12.21 us | 13.78 us +13% | 29.96 us +145% |
| `tentib_load` | 185.98 us | 204.24 us +10% | 368.41 us +98% |
| `tentib_reload_same` | 31.40 us | 35.43 us +13% | 52.67 us +68% |
| `tentib_load_same_shape` | 140.26 us | 155.83 us +11% | 308.20 us +120% |
| `span_forward_off` | 18 ns | 19 ns +6% | 40 ns +122% |
| `span_forward_json` | 2.74 us | 6.03 us +120% | 9.69 us +254% |
| `span_forward_protobuf` | 3.33 us | 6.83 us +105% | 11.29 us +239% |
| `semantic_parse_768` | 29.04 us | 31.79 us +9% | 73.96 us +155% |
| `semantic_keep_768` | 1.80 us | 1.98 us +10% | 4.13 us +129% |
| `semantic_find_1000x768` | 754.29 us | 816.14 us +8% | 1.62 ms +115% |
| `speech_plan_sentence` | 55.49 us | 61.02 us +10% | 137.33 us +147% |
| `speech_render_sentence` | 18.90 ms | 23.48 ms +24% | 44.48 ms +135% |
| `req_index_short` | 420 ns | 461 ns +10% | 1.37 us +226% |
| `req_index_1mb` | 481.43 us | 540.05 us +12% | 1.15 ms +139% |
| `compress_ws_1mb` | 2.06 ms | 2.28 ms +11% | 4.66 ms +127% |
| `compact_240_messages` | 91.94 us | 100.86 us +10% | 251.26 us +173% |
| `prune_80_calls` | 194.19 us | 247.76 us +28% | 557.79 us +187% |

---

Generated by `./scripts/bench-history.sh`. Full history in `bench-history.csv`.
