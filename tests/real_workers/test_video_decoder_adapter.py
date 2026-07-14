from classroom_face_pipeline.modular.adapters.video_decoder import OpenCvVideoDecoderAdapter
from real_worker_test_helpers import write_mp4


def test_opencv_video_decoder_reads_metadata_and_frames(tmp_path) -> None:
    video = write_mp4(tmp_path / "tiny.mp4")
    adapter = OpenCvVideoDecoderAdapter()

    metadata = adapter.inspect(video)
    frames = list(adapter.iterate_frame_info(video))

    assert metadata.width == 64
    assert metadata.height == 48
    assert metadata.declared_frame_rate is not None
    assert len(frames) == 4
    assert all(frame.decode_status == "decoded" for frame in frames)
    assert all(frame.frame_checksum for frame in frames)

