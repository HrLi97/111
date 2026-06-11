import logging
from minio import Minio
from minio.error import S3Error

def upload_to_moss(local_file_path, moss_file_path):
    bucket_name = "shanhai"
    client = Minio("s3.mediacloud.imgo.tv",
        access_key="TmCrrtYpiMQ1aB1O",
        secret_key="ud6tj4EQuOpA3NNFfMNo0E4zCYdyI6Lt",)
    try:
        client.fput_object(bucket_name, moss_file_path, local_file_path)
        return moss_file_path
    except S3Error as exc:
        logging.error(f"moss传输错误: {exc}")
        return None