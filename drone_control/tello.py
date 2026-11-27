import socket
import threading
import time

from drone_control.stats import Stats


class Tello:
    def __init__(self):
        self.local_ip = ''
        self.local_port = 8889
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.socket.bind((self.local_ip, self.local_port))
        except OSError:
            self.socket.close()
            raise

        self.tello_ip = '192.168.10.1'
        self.tello_port = 8889
        self.tello_adderss = (self.tello_ip, self.tello_port)
        self.log = []
        self._command_lock = threading.Lock()
        self.MAX_TIME_OUT = 15.0

    def send_command(self, command, timeout=None):
        """Send an SDK command and return reply text, or None on timeout."""
        timeout = self.MAX_TIME_OUT if timeout is None else timeout
        with self._command_lock:
            stat = Stats(command, len(self.log))
            self.log.append(stat)
            self.socket.settimeout(timeout)
            self.socket.sendto(command.encode('utf-8'), self.tello_adderss)
            print(f'sending command: {command} to {self.tello_ip}')

            deadline = time.monotonic() + timeout
            while (remaining := deadline - time.monotonic()) > 0:
                self.socket.settimeout(remaining)
                try:
                    response, sender = self.socket.recvfrom(1024)
                except TimeoutError:
                    break
                if sender == self.tello_adderss:
                    reply = response.decode('utf-8', errors='replace').strip()
                    stat.add_response(response)
                    print(f'from {sender}: {reply}')
                    return reply

            print(f'Max timeout exceeded... command {command}')
            return None

    def on_close(self):
        with self._command_lock:
            self.socket.close()

    def get_log(self):
        return self.log
