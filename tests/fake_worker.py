# SPDX-License-Identifier: MIT
from larex_action.worker import WorkerResponse, WorkerStatus


def worker(connection, options):
    with connection:
        connection.send(WorkerStatus('loaded'))
        while (request := connection.recv()) is not None:
            if request.file_name == 'page-2.png' and request.task == 'layout':
                connection.send(WorkerResponse(None))
                continue
            summary = f'{options.version}|{request.task}|{request.scope}|{",".join(request.ids)}|'
            summary += f'{request.layout_threshold}|{request.text_index}|'
            summary += f'{request.image.decode()}|{(request.xml or b"").decode()}'
            connection.send(WorkerResponse(summary.encode()))
