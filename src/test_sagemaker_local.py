import os
import sagemaker
from config_wine import settings

session = getattr(sagemaker, "LocalSession")()
session.config = {"local": {"local_code": True}}
role = "arn:aws:iam::123456789012:role/FakeSageMakerRole"

estimator_module = getattr(sagemaker, "estimator")
local_estimator = estimator_module.Estimator(
    image_uri="sagemaker-custom-wine:latest",
    role=role,
    instance_count=1,
    instance_type="local",
    sagemaker_session=session
)

data_dir = os.path.abspath("data")
local_estimator.fit({"train": f"file://{data_dir}"})
print("SUCCESS: SageMaker Custom Container logic executed faultlessly in local simulation mode!")
