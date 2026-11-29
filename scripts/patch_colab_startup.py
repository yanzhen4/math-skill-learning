"""Give Colab's websocket handshake time to finish before executing code."""
from pathlib import Path

import colab_cli.runtime

path = Path(colab_cli.runtime.__file__)
source = path.read_text()
old = '                    self._kernel_client.start()\n                    self._apply_ws_hook()'
new = '''                    self._kernel_client.start(timeout=30)
                    # CS230: the default 10s websocket wait can expire before on_open.
                    ws = self._kernel_client._manager.client
                    if not ws.connection_ready.wait(timeout=60):
                        self.stop()
                        self._kernel_client = None
                        raise requests.exceptions.ConnectTimeout(
                            "Colab websocket startup timed out"
                        )
                    self._apply_ws_hook()'''
if '# CS230: the default 10s websocket wait' in source:
    print('Colab startup patch already installed')
elif old in source:
    path.write_text(source.replace(old, new, 1))
    print('Installed bounded websocket startup wait')
else:
    raise RuntimeError('Unexpected Colab CLI version; startup patch not applied')
