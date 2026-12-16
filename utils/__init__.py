_LAZY_EXPORTS = {
    "LoggerFactory": ".log_util",
    "ConfigurableLogger": ".log_util",
    "UARTModuleLogger": ".log_util",
    "DataPipelineLogger": ".log_util",
    "Point": ".point",
    "CameraIntrinsics": ".focal_distance_util",
    "FocalDistanceCalculator": ".focal_distance_util",
    "reference_size_dict": ".focal_distance_util",
    "CameraMiscUtil": ".camera_misc_util",
    "DeviceCameraInfo": ".camera_misc_util",
}


def __getattr__(name: str):
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        import importlib
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_LAZY_EXPORTS.keys())