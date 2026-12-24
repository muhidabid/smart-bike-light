import platform


# Detect whether we're running on a Raspberry Pi.
def _is_raspberry_pi():
    if platform.system() != "Linux":
        return False
    try:
        with open("/proc/device-tree/model", "r") as f:
            model = f.read().lower()
        return "raspberry pi" in model
    except Exception:
        pass
    try:
        with open("/etc/os-release", "r") as f:
            os_release = f.read().lower()
        return "raspbian" in os_release or "raspberry pi os" in os_release
    except Exception:
        return False


if _is_raspberry_pi():
    import lgpio

    # GPIO chip/pin for the toggle switch; update to match your wiring.
    CHIP = 0
    PIN = 26
    h = lgpio.gpiochip_open(CHIP)
    lgpio.gpio_claim_input(h, PIN)
    state = lgpio.gpio_read(h, PIN)
else:
    lgpio = None
    CHIP = None
    PIN = None
    h = None
    state = 0


# Convert raw GPIO state into a boolean (True = pressed).
def read_toggle_state(state):

    try:
        result = None
        print("Reading toggle state...")

        if state == 1:
            result = True
        else:
            result = False

    except KeyboardInterrupt:
        if lgpio is not None and h is not None:
            lgpio.gpiochip_close(h)

    return result
