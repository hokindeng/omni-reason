"""Durable requests, consumed collectively at completed-attempt boundaries."""
from pathlib import Path
import re
import time
import uuid
from .common import read, write_json

ACTIONS = ('weights', 'full', 'save-stop')


def submit(run, action, target=None, request_id=None):
    if action not in ACTIONS or (target is not None and (type(target) is not int or target < 0)):
        raise ValueError('Invalid action or completed-attempt target')
    identity = request_id or uuid.uuid4().hex
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',identity):
        raise ValueError('Invalid request ID')
    request = dict(id=identity,action=action,target_completed_attempt=target,created=time.time())
    write_json(Path(run)/'control/requests'/f'{identity}.json',request)
    return request


class Control:
    def __init__(self, run):
        self.root = Path(run)/'control'

    def pending(self, completed):
        ready = []
        for path in sorted((self.root/'requests').glob('*.json')):
            if (self.root/'receipts'/path.name).exists():
                continue
            request = read(path)
            if request.get('id') != path.stem or request.get('action') not in ACTIONS:
                raise ValueError('Malformed control request '+str(path))
            target = request.get('target_completed_attempt')
            if target is not None and (type(target) is not int or target < 0):
                raise ValueError('Malformed command target')
            if target is not None and target < completed:
                self.ack(request,completed,status='rejected',reason='target_already_passed')
            elif target is None or target == completed:
                ready.append(request)
        return ready

    def ack(self, request, completed, **values):
        write_json(self.root/'receipts'/f"{request['id']}.json",dict(
            id=request['id'],action=request['action'],completed_attempt=completed,time=time.time(),**values))


def wait_receipt(run, request_id, timeout=300, poll=2):
    deadline = time.monotonic()+timeout
    path = Path(run)/'control/receipts'/f'{request_id}.json'
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('Trainer has not acknowledged save completion; do not terminate it')
        time.sleep(min(poll,max(0,deadline-time.monotonic())))
    return read(path)

