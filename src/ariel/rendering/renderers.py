"""Render MuJoCo scenes to single frames and videos.

Todo:
----
    [ ] ".rotate" as superclass method?
    [ ] Better documentation
"""

# Standard library
import math
from pathlib import Path

import mujoco

# Third-party libraries
from PIL import Image

# Local libraries
from ariel import log
from ariel.rendering.file_ops import generate_save_path
from ariel.rendering.video_recorder import VideoRecorder


def _step_to(model: mujoco.MjModel, data: mujoco.MjData, time: float) -> None:
    """Step the simulation until its clock reaches ``time``.

    Steps use the model's own timestep, so each video frame shows exactly
    one frame's worth of simulated time on average.

    Parameters
    ----------
    model : mujoco.MjModel
        The model, whose ``opt.timestep`` sets the step.
    data : mujoco.MjData
        The state to advance.
    time : float
        The simulated time, in seconds, of the next frame.
    """
    # A small tolerance, so a clock that lands on the frame time stops
    steps = math.ceil((time - data.time) / model.opt.timestep - 1e-9)
    mujoco.mj_step(model, data, nstep=max(steps, 1))


def single_frame_renderer(  # ruff: ignore[too-many-parameters]
    model: mujoco.MjModel,
    data: mujoco.MjData,
    steps: int = 1,
    width: int = 480,
    height: int = 640,
    cam_fovy: float | None = None,
    cam_pos: tuple[float, float, float] | None = None,
    cam_quat: tuple[float, float, float] | None = None,
    *,
    show: bool = False,
    save: bool = False,
    save_path: str | Path | None = None,
) -> Image.Image:
    # Reset state and time of simulation
    """Simulate `steps` steps, render one frame and return the image.

    Returns
    -------
    Image.Image
        The rendered frame.
    """
    mujoco.mj_resetData(model, data)

    # MuJoCo visualisation configuration
    viz_options = mujoco.MjvOption()

    # Update rendering engine
    camera = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        "ortho-cam",
    )

    # If camera not found, keep -1: MuJoCo's free (default) camera
    if camera == -1:
        msg = "Camera 'ortho-cam' not found. Using default camera."
        log.debug(msg)
    else:
        model.cam_fovy[camera] = cam_fovy or model.cam_fovy[camera]
        model.cam_pos[camera] = cam_pos or model.cam_pos[camera]
        model.cam_quat[camera] = cam_quat or model.cam_quat[camera]
        model.cam_sensorsize[camera] = [width, height]

    # Call rendering engine
    with mujoco.Renderer(
        model,
        width=width,
        height=height,
    ) as renderer:
        # Move simulation forward one iteration/step
        mujoco.mj_step(model, data, nstep=steps)

        # Update the renderer's camera
        renderer.update_scene(
            data,
            scene_option=viz_options,
            camera=camera,
        )

        # Generate frame using rendering engine
        frame = renderer.render()

        # Convert frame into an image which can be shown
        img: Image.Image = Image.fromarray(frame)

    # Save image locally
    if save is True:
        if save_path is None:
            save_path = generate_save_path(file_path="img.png")
        img.save(save_path, format="png")

    # Show image
    if show is True:
        img.show()

    # Return image
    return img


def video_renderer(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    duration: float = 10.0,
    video_recorder: VideoRecorder | None = None,
    cam_fovy: float | None = None,
    cam_pos: tuple[float] | None = None,
    cam_quat: tuple[float] | None = None,
) -> None:
    """
    Render a video of the simulation using MuJoCo's rendering engine.

    Parameters
    ----------
    model
        The MuJoCo model to render.
    data
        The MuJoCo data to render.
    duration
        The duration of the video in seconds, by default 10.0
    video_recorder
        The video recorder to use, by default None
    """
    # Get video recorder
    if video_recorder is None:
        video_recorder = VideoRecorder()

    # MuJoCo visualisation configuration
    viz_options = mujoco.MjvOption()

    # Reset state and time of simulation
    mujoco.mj_resetData(model, data)

    # Frame k shows the simulation at k / fps seconds
    frame_time = 1 / video_recorder.fps

    # Update rendering engine
    camera = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        "ortho-cam",
    )

    # If camera not found, keep -1: MuJoCo's free (default) camera
    if camera == -1:
        msg = "Camera 'ortho-cam' not found. Using default camera."
        log.debug(msg)
    else:
        model.cam_fovy[camera] = (
            cam_fovy if cam_fovy is not None else model.cam_fovy[camera]
        )
        model.cam_pos[camera] = (
            cam_pos if cam_pos is not None else model.cam_pos[camera]
        )
        model.cam_quat[camera] = (
            cam_quat if cam_quat is not None else model.cam_quat[camera]
        )
        model.cam_sensorsize[camera] = [
            video_recorder.width,
            video_recorder.height,
        ]

    # Call rendering engine
    with mujoco.Renderer(
        model,
        width=video_recorder.width,
        height=video_recorder.height,
    ) as renderer:
        frames = 0
        while data.time < duration:
            # Move the simulation to the next frame's time
            frames += 1
            _step_to(model, data, frames * frame_time)

            # Update rendering engine
            renderer.update_scene(
                data,
                scene_option=viz_options,
                camera=camera,
            )

            # Save frame
            video_recorder.write(frame=renderer.render())

    # Exit (and save locally) the generated video
    msg = "Finish video rendering"
    num_frames = video_recorder.frame_count
    log.debug(f"--> {msg}: {num_frames=}")
    video_recorder.release()


def tracking_video_renderer(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    duration: float = 10.0,
    video_recorder: VideoRecorder | None = None,
    geom_to_track: str = "robot-core",
    tracking_distance: float = 1.5,
    tracking_azimuth: float = 135,
    tracking_elevation: float = -30,
) -> None:
    """
    Render a video of the simulation with camera tracking the "core" module.

    Parameters
    ----------
    model
        The MuJoCo model to render.
    data
        The MuJoCo data to render.
    duration
        The duration of the video in seconds, by default 10.0
    video_recorder
        The video recorder to use, by default None
    geom_to_track
        The name of the body to track, by default "robot-core"
    tracking_distance
        The distance of the camera from the body, by default 1.5
    tracking_azimuth
        The azimuth angle of the camera, by default 135
    tracking_elevation
        The elevation angle of the camera, by default -30
    """
    # Get video recorder
    if video_recorder is None:
        video_recorder = VideoRecorder()

    # MuJoCo visualisation configuration
    viz_options = mujoco.MjvOption()

    # Reset state and time of simulation
    mujoco.mj_resetData(model, data)

    # Find the body to track by exact name first, then fall back to any body
    # whose name contains "core".  mj_name2id returns -1 (not an exception)
    # when the name is not found.
    core_body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        geom_to_track,
    )
    if core_body_id == -1:
        msg = (
            f"Body '{geom_to_track}' not found - scanning for any 'core' body."
        )
        log.warning(msg)
        core_body_id = next(
            (
                i
                for i in range(model.nbody)
                if "core"
                in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "")
            ),
            None,
        )
    if core_body_id is not None:
        log.info(f"Tracking body ID: {core_body_id}")
    else:
        log.warning("No 'core' body found - using default free camera.")

    # Frame k shows the simulation at k / fps seconds
    frame_time = 1 / video_recorder.fps

    # Build the tracking camera once (reused every frame)
    if core_body_id is not None:
        tracking_cam = mujoco.MjvCamera()
        tracking_cam.type = int(mujoco.mjtCamera.mjCAMERA_TRACKING)
        tracking_cam.trackbodyid = core_body_id
        tracking_cam.distance = tracking_distance
        tracking_cam.azimuth = tracking_azimuth
        tracking_cam.elevation = tracking_elevation
    else:
        tracking_cam = None

    # Call rendering engine
    with mujoco.Renderer(
        model,
        width=video_recorder.width,
        height=video_recorder.height,
    ) as renderer:
        frames = 0
        while data.time < duration:
            # Move the simulation to the next frame's time
            frames += 1
            _step_to(model, data, frames * frame_time)

            renderer.update_scene(
                data,
                scene_option=viz_options,
                camera=tracking_cam,
            )

            # Save frame
            video_recorder.write(frame=renderer.render())

    # Exit (and save locally) the generated video
    msg = "Finish video rendering"
    num_frames = video_recorder.frame_count
    log.info(f"[bold green] --> {msg} [/bold green]: {num_frames=}")
    video_recorder.release()
