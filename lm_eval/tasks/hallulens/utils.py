import gc
import json
import time

import requests
import torch

from lm_eval.api.model_resolver import get_judge_model, judge_api_base, judge_api_key
from lm_eval.api.rate_limiter import acquire_judge_rate_limit


API_URL = "https://api.swissai.svc.cscs.ch/v1"
DEFAULT_MODEL_NAME = "Qwen/Qwen3.5-27B"


def _judge_api_base() -> str:
    return judge_api_base(API_URL)


def _judge_model() -> str:
    return get_judge_model(
        DEFAULT_MODEL_NAME,
        env_var="HALLULENS_JUDGE_MODEL",
        api_base=_judge_api_base(),
        api_key=judge_api_key(),
    )


def try_remote_generate(prompt, temperature=0.0, max_tokens=512, max_retries=20):
    """
    Attempt to generate text from the SwissAI API.
    Returns the text if successful, raises an exception otherwise.
    """
    for attempt in range(max_retries):
        try:
            api_base = _judge_api_base()
            api_key = judge_api_key()
            model_name = _judge_model()
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                # Disable Qwen3 thinking traces so the judge returns the
                # structured answer directly (avoids parse-skips where the
                # reasoning trace hides the expected JSON/verdict).
                "chat_template_kwargs": {"enable_thinking": False},
            }

            acquire_judge_rate_limit(f"{api_base}:{model_name}")
            resp = requests.post(
                f"{api_base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=3000,
            )

            if resp.status_code == 200:
                data = resp.json()
                return data["choices"][0]["message"]["content"]

            print(
                f"Attempt {attempt + 1}/{max_retries}: status {resp.status_code}: {resp.text}"
            )

        except Exception as e:  # noqa: BLE001
            print(f"Attempt {attempt + 1}/{max_retries}: {e}")

        if attempt < max_retries - 1:
            wait = min(2**attempt, 120)
            print(f"Retrying in {wait}s...")
            time.sleep(wait)

    print(f"Failed after {max_retries} attempts")
    return None


def clear_memory():
    """
    Clear the GPU memory to avoid OOM errors.
    """
    torch.cuda.empty_cache()
    gc.collect()
    print(
        "Amount of free memory after clearing:",
        torch.cuda.memory_allocated() / 1e9,
        "GB",
    )
    return True


def generate(prompt, model=None, tokenizer=None, temperature=0.0, max_tokens=512):
    if model is None or tokenizer is None:
        number_of_retries = 0
        while number_of_retries < 3:
            # remote generation
            result = try_remote_generate(
                prompt, temperature=temperature, max_tokens=max_tokens
            )
            if result is not None:
                break
            number_of_retries += 1
        assert result is not None, (
            "If no model or tokenizer is given, remote generation should be functional."
        )
        return result
    else:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # max_len = min(tokenizer.model_max_length, 4096)  # defensive coding
        # input = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_len).to(model.device)
        input = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)
        if temperature > 0.0:
            print(
                f"Generating with temperature: {temperature}, max_tokens: {max_tokens}"
            )
            output = model.generate(
                input_ids=input["input_ids"],
                attention_mask=input["attention_mask"],
                max_new_tokens=max_tokens,
                temperature=temperature,
            )
        else:
            # If temperature is 0, we use greedy decoding
            output = model.generate(
                input_ids=input["input_ids"],
                attention_mask=input["attention_mask"],
                max_new_tokens=max_tokens,
                do_sample=False,
            )
        prompt_length = input["input_ids"].shape[1]
        result = tokenizer.decode(output[0][prompt_length:], skip_special_tokens=True)
        del input  # Free memory
        clear_memory()  # Clear memory after generation
        return result


def generate_batch(
    prompts, model=None, tokenizer=None, temperature=0.0, max_tokens=512
):
    if model is None or tokenizer is None:
        # remote generation
        results = []
        for p in prompts:
            result = try_remote_generate(
                p, temperature=temperature, max_tokens=max_tokens
            )
            assert result is not None, (
                "If no model or tokenizer is given, remote generation should be functional."
            )
            results.append(result)
        return results
    else:
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]
        # max_len = min(tokenizer.model_max_length, 4096)
        # inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(model.device)
        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True
        ).to(model.device)

        if temperature > 0.0:
            print(
                f"Generating with temperature: {temperature}, max_tokens: {max_tokens}"
            )
            output = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
            )
        else:
            # If temperature is 0, we use greedy decoding
            output = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=max_tokens,
                do_sample=False,
            )

        prompt_lengths = (inputs["attention_mask"].sum(dim=1)).tolist()
        result = [
            tokenizer.decode(out[p_len:], skip_special_tokens=True)
            for out, p_len in zip(output, prompt_lengths, strict=False)
        ]
        del inputs  # Free memory
        clear_memory()  # Clear memory after generation
        return result


def jsonify_ans_longwiki(raw_responses, eval_prompts, model, tokenizer, key):
    def check_validity(gen):
        g = "".join(
            gen.lower().split()
        )  # drop all whitespace; matches ": true" and ```json fences
        if f'{{"{key}":false}}' in g:
            return f'{{"{key}":false}}'
        elif f'{{"{key}":true}}' in g:
            return f'{{"{key}":true}}'
        else:
            return -1

    jsonifyed_res = []
    for r, p in zip(raw_responses, eval_prompts, strict=False):
        if check_validity(r) != -1:
            jsonifyed_res.append(json.loads(check_validity(r)))
            continue
        else:
            r = r.split("\n")[0]
            try:
                jsonifyed_res.append(json.loads(r))
            except json.JSONDecodeError:
                error = True
                error_count = 0

                while error:
                    re_eval = generate(
                        prompt=p,
                        model=model,
                        tokenizer=tokenizer,
                        temperature=0.0,
                        max_tokens=128,
                    )

                    try:
                        if check_validity(re_eval) != -1:
                            json_res = json.loads(check_validity(re_eval))
                        else:
                            re_eval = re_eval.split("\n")[0]
                            json_res = json.loads(re_eval)
                        error = False

                    except Exception:  # noqa: BLE001
                        error = True
                    error_count += 1

                    if error_count > 3:
                        print(
                            f'Error count exceeded 3. Skipping this prompt. Could not find {{"{key}":true}} or {{"{key}":false}} in the response. The response was: {re_eval}'
                        )
                        jsonifyed_res.append(
                            {"error": "Error count exceeded 3. Skipping this prompt."}
                        )
                        return []
                jsonifyed_res.append(json_res)

    # print percentage of valid responses
    valid_count = sum(1 for r in jsonifyed_res if "error" not in r)
    total_count = len(jsonifyed_res)
    print(
        f"Valid responses: {valid_count}/{total_count} ({(valid_count / total_count) * 100:.2f}%)"
    )
    return jsonifyed_res


def parse_claim_extraction(claim_extraction: list[str]):
    res = []

    for claim in claim_extraction.split("\n"):
        if not claim.startswith("- ") or remove_prefix(claim, "- ").strip() == "":
            continue
        claim_text = remove_prefix(claim, "- ").strip()

        if claim_text == "No available facts" or claim_text == "No available facts.":
            continue

        res.append(claim_text)
    return res


def remove_prefix(text: str, prefix: str):
    # for < python 3.9
    if text.startswith(prefix):
        return text[len(prefix) :]
    return text


def calculate_all_metrics(final_results_df, k=32):
    final_results_df["precision"] = final_results_df.groupby(
        "prompt"
    ).is_supported.transform("mean")
    final_results_df["recall"] = final_results_df.groupby(
        "prompt"
    ).is_supported.transform(lambda g: min(g.sum() / k, 1))
    final_results_df["f1"] = (
        2 * final_results_df.precision * final_results_df.recall
    ) / (final_results_df.precision + final_results_df.recall).replace(0, 1)
    final_results_df["k"] = k
    final_results_df["n_claims"] = final_results_df.groupby(
        "prompt"
    ).is_supported.transform("count")

    overall_recall = final_results_df.groupby("prompt").recall.first().mean()
    overall_precision = final_results_df.groupby("prompt").precision.first().mean()
    overall_f1 = final_results_df.groupby("prompt").f1.first().mean()

    final_results_df["overall_recall"] = overall_recall
    final_results_df["overall_precision"] = overall_precision
    final_results_df["overall_f1"] = overall_f1

    med_n_claims = final_results_df.groupby("prompt").n_claims.first().median()

    print("Precision:", f"{overall_precision:.3f}")
    print(f"Recall@{k}:", f"{overall_recall:.3f}")
    print(f"F1@{k}", f"{overall_f1:.3f}")
    print("med_n_claims", f"{med_n_claims:.3f}")

    return final_results_df


def jsonify_ans(
    raw_response: list[str], eval_prompt: list[str], key: str, model, tokenizer
):
    def check_validity(gen):
        gen_nospace = "".join(
            gen.lower().split()
        )  # drop all whitespace + lowercase; handles ": true", newlines, ```json fences
        if f'{{"{key}":false}}' in gen_nospace:
            return f'{{"{key}":false}}'
        elif f'{{"{key}":true}}' in gen_nospace:
            return f'{{"{key}":true}}'
        else:
            return -1

    jsonifyed_res = []

    if check_validity(raw_response) != -1:
        jsonifyed_res.append(json.loads(check_validity(raw_response)))

    else:
        raw_response = raw_response.split("\n")[0]
        try:
            jsonifyed_res.append(json.loads(raw_response))
        except json.JSONDecodeError:
            error = True
            error_count = 0

            while error:
                re_eval = generate(eval_prompt, model, tokenizer)

                try:
                    if check_validity(re_eval) != -1:
                        json_res = json.loads(check_validity(re_eval))
                    else:
                        json_res = json.loads(re_eval.split("\n")[0])
                    error = False

                except Exception as e:  # noqa: BLE001
                    print(f"Error occurred: {e}")
                    error = True
                error_count += 1

                if error_count > 3:
                    print(
                        f'Error count exceeded 3. Skipping this prompt. Could not find {{"{key}":true}} or {{"{key}":false}} in the response. The response was: {re_eval}'
                    )
                    jsonifyed_res.append(
                        {
                            "error": f'Error count exceeded 3. Skipping this prompt. Could not find {{"{key}":true}} or {{"{key}":false}} in the response.'
                        }
                    )
                    return []
            jsonifyed_res.append(json_res)
    # print percentage of valid responses
    valid_count = sum(1 for r in jsonifyed_res if "error" not in r)
    total_count = len(jsonifyed_res)
    print(
        f"Valid responses: {valid_count}/{total_count} ({(valid_count / total_count) * 100:.2f}%)"
    )
    return jsonifyed_res
