"""Check that this process has local socket access and internet egress is blocked."""

import errno
import socket


def check():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.create_connection(server.getsockname(), timeout=2):
            connection, _ = server.accept()
            connection.close()
    try:
        with socket.create_connection(("1.1.1.1", 443), timeout=2):
            raise RuntimeError("External network access was available.")
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.EACCES, errno.ENETUNREACH, errno.EHOSTUNREACH):
            raise
    print("Loopback reachable and external TCP blocked.")


if __name__ == "__main__":
    check()
