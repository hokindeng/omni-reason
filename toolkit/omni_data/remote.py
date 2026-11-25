"""AWS access to resources that are not on Platform: recorded outputs and evaluation indexes.

Verified, resumable transfers come from the omni-reason package (pip install omni-reason).
"""
try:
    from omni_reason_downloads import StorageError, atomic_json, download, sha  # noqa: F401
except ImportError:
    raise ImportError('Install the download client in this environment: python -m pip install "omni-reason>=1.1.0"') from None


def storage_error(exc, resource=None):
    code = getattr(exc, 'response', {}).get('Error', {}).get('Code', type(exc).__name__)
    if code in {'AccessDenied', '403', 'Forbidden'}:
        message = ('Access is not granted to this object/version. Request access through docs/access.md; '
                   'Data needs both release indexes and selected original source versions.')
    elif code in {'NoCredentialsError', 'PartialCredentialsError', 'ProfileNotFound'}:
        message = 'Configure your granted AWS identity/profile, then repeat the command. See docs/access.md.'
    elif code in {'ExpiredToken', 'ExpiredTokenException', 'InvalidAccessKeyId', 'SignatureDoesNotMatch', 'TokenRefreshRequired', 'UnauthorizedSSOTokenError', 'SSOTokenLoadError'}:
        message = 'Refresh your AWS login or temporary access, then repeat the command. Do not share credentials.'
    elif code in {'NoSuchKey', 'NoSuchVersion', '404', 'NotFound'}:
        message = 'The requested resource/version is unavailable. Report this URI and error code to the project team.'
    elif code in {'EndpointConnectionError', 'ConnectTimeoutError', 'ReadTimeoutError', 'ConnectionClosedError'}:
        message = 'Storage connection failed. Check connectivity and repeat the same command; verified downloads are reusable.'
    else:
        message = 'Storage request failed. Report the error code and resource URI through docs/access.md.'
    return StorageError(code, message, resource)


class _StorageClient:
    def __init__(self, client): self._client = client

    def __getattr__(self, name):
        method = getattr(self._client, name)
        if name not in {'head_object', 'get_object'}: return method
        def call(**kwargs):
            from botocore.exceptions import BotoCoreError, ClientError
            try: return method(**kwargs)
            except (BotoCoreError, ClientError) as exc:
                uri = 's3://' + kwargs['Bucket'] + '/' + kwargs['Key']
                raise storage_error(exc, uri) from None
        return call


def client(profile=None):
    try:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError
    except ImportError:
        raise StorageError('MissingDependency', 'Install boto3 in this Python environment: python -m pip install boto3') from None
    try:
        return _StorageClient(boto3.Session(profile_name=profile).client('s3', config=Config(
            retries={'mode': 'standard', 'max_attempts': 5}, connect_timeout=15, read_timeout=120)))
    except BotoCoreError as exc:
        raise storage_error(exc) from None
