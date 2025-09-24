from sagemaker.serverless import ServerlessInferenceConfig

def deploy(endpoint_name: str, role_arn: str, instance_type: str, region: str):
    print(f"[+] Deploying endpoint '{endpoint_name}' in {region} ...")

    hub = {
        "HF_MODEL_ID": "distilbert-base-uncased-finetuned-sst-2-english",
        "HF_TASK": "text-classification",
    }

    boto_sess = boto3.Session(region_name=region)
    sm_session = SageSession(boto_session=boto_sess)

    model = HuggingFaceModel(
        env=hub,
        role=role_arn,
        transformers_version="4.28.1",
        pytorch_version="2.0.0",
        py_version="py310",      # if image not found, switch to "py39"
        sagemaker_session=sm_session,
    )

    # ---- Serverless (no hourly charge) ----
    serverless_cfg = ServerlessInferenceConfig(
        memory_size_in_mb=4096,  # 2–6 GB is fine for DistilBERT; bump if needed
        max_concurrency=1        # we only demo; keep it at 1
    )

    predictor = model.deploy(
        serverless_inference_config=serverless_cfg,
        endpoint_name=endpoint_name,
        wait=True,
    )

    print(f"[✓] Endpoint is InService: {endpoint_name} (serverless)")
    return endpoint_name
