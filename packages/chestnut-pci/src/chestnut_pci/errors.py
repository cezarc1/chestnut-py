class ChestnutError(Exception):
    pass


class LibUsbError(ChestnutError):
    def __init__(self, operation: str, code: int) -> None:
        self.operation = operation
        self.code = code
        super().__init__(f"{operation} failed with libusb error code {code}")


class UsbTransferError(ChestnutError):
    def __init__(self, request: int, expected: int, actual: int) -> None:
        self.request = request
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"USB control request 0x{request:02X} transferred {actual} bytes; expected {expected}",
        )


class DeviceDisconnectedError(UsbTransferError, LibUsbError):
    def __init__(self, operation: str, code: int) -> None:
        self.operation = operation
        self.code = code
        self.request = -1
        self.expected = 0
        self.actual = 0
        msg = f"Chestnut USB device disconnected during {operation} (libusb error code {code})"
        ChestnutError.__init__(self, msg)
