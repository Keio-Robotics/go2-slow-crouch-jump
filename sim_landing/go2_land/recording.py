"""Physics-rate sampling without changing contact history/timestamps."""
from isaaclab.managers import RecorderManagerBaseCfg, RecorderTerm, RecorderTermCfg
from isaaclab.managers.recorder_manager import DatasetExportMode
from isaaclab.utils import configclass


class LandRecorder(RecorderTerm):
    def record_pre_step(self):
        self._env.land.begin_step()
        return None, None

    def record_post_physics_decimation_step(self):
        self._env.land.sample_physics()
        if self._env.debug_dump is not None:
            self._env.debug_dump.end_tick()
        return None, None


@configclass
class LandRecordersCfg(RecorderManagerBaseCfg):
    dataset_export_mode = DatasetExportMode.EXPORT_NONE
    export_in_record_pre_reset = False
    export_in_close = False
    loads = RecorderTermCfg(class_type=LandRecorder)
