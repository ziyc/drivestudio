from typing import List, Callable
import os
import joblib
import logging
import argparse
import numpy as np

from drive2sim.recon.preprocess.smpl.extract import run_4DHumans
from drive2sim.recon.preprocess.smpl.postprocess import match_and_postprocess

logger = logging.getLogger()

def extract_humanpose(
    scene_dir,
    projection_fn: Callable,
    camera_list: List[str],
    save_temp: bool=True,
    verbose: bool=False,
    fps: int=12
):
    """Extract human pose from the waymo dataset
    
    Args:
        scene_dir: str, path to the scene directory
        save_temp: bool, whether to save the intermediate results
        verbose: bool, whether to visualize debug images
        fps: int, FPS for the visualization video
    """
    # project human boxes to 2D image space
    GTTracks_meta = projection_fn(
        scene_dir, camera_list=camera_list,
        save_temp=save_temp, verbose=verbose,
        narrow_width_ratio=0.2, fps=fps
    )
    
    # run 4DHuman to get predicted human tracks with SMPL parameters
    PredTracks_meta = run_4DHumans(
        scene_dir, camera_list=camera_list,
        save_temp=save_temp, verbose=verbose, fps=fps
    )
    
    # match the predicted tracks with the ground truth tracks
    smpl_meta = match_and_postprocess(
        scene_dir, camera_list=camera_list,
        GTTracksDict=GTTracks_meta, PredTracksDict=PredTracks_meta,
        save_temp=save_temp, verbose=verbose, fps=fps
    )
    
    joblib.dump(
        smpl_meta,
        os.path.join(scene_dir, "humanpose", "smpl.pkl")
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data converter arg parser")
    parser.add_argument("--data_root", type=str, required=True, help="root path of waymo dataset")
    parser.add_argument("--dataset", type=str, default="waymo", help="dataset name")
    parser.add_argument(
        "--scene_ids",
        default=None,
        type=int,
        nargs="+",
        help="scene ids to be processed, a list of integers separated by space. Range: [0, 798] for training, [0, 202] for validation",
    )
    parser.add_argument(
        "--split_file", type=str, default=None, help="Split file in data/waymo_splits"
    )
    parser.add_argument(
        "--start_idx",
        type=int,
        default=0,
        help="If no scene id or split_file is given, use start_idx and num_scenes to generate scene_ids_list",
    )
    parser.add_argument(
        "--num_scenes",
        type=int,
        default=200,
        help="number of scenes to be processed",
    )
    parser.add_argument(
        "--save_temp",
        action="store_true",
        help="Whether to save the intermediate results",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Whether to visualize the intermediate results",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=12,
        help="FPS for the visualization video if verbose is True",
    )
    # drive2sim: chỉ số camera cần dựng SMPL, thay CAMERA_LIST của dataset; bắt buộc với phenikaa
    # (số và thứ tự camera khác nhau giữa các cảnh).
    parser.add_argument("--cameras", type=int, nargs="+", default=None)
    args = parser.parse_args()
    
    if args.dataset == "waymo":
        from drive2sim.recon.preprocess.waymo.human import project_human_boxes, CAMERA_LIST
    elif args.dataset == "pandaset":
        from drive2sim.recon.preprocess.pandaset.human import project_human_boxes, CAMERA_LIST
    elif args.dataset == "argoverse":
        from drive2sim.recon.preprocess.argoverse.human import project_human_boxes, CAMERA_LIST
    elif args.dataset == "nuscenes":
        from drive2sim.recon.preprocess.nuscenes.human import project_human_boxes, CAMERA_LIST
    elif args.dataset == "kitti":
        from drive2sim.recon.preprocess.kitti.human import project_human_boxes, CAMERA_LIST
    elif args.dataset == "kitti360":
        from drive2sim.recon.preprocess.kitti360.human import project_human_boxes, CAMERA_LIST
    elif args.dataset == "nuplan":
        from drive2sim.recon.preprocess.nuplan.human import project_human_boxes, CAMERA_LIST
    elif args.dataset == "physicalai":
        from drive2sim.recon.preprocess.physicalai.human import project_human_boxes, CAMERA_LIST
    elif args.dataset == "phenikaa":
        from drive2sim.recon.preprocess.phenikaa.human import project_human_boxes, CAMERA_LIST
    elif args.dataset == "standard":
        from drive2sim.recon.preprocess.phenikaa.human import project_human_boxes, CAMERA_LIST
    else:
        raise ValueError(
            f"Unknown dataset {args.dataset}, please choose from waymo, pandaset, argoverse, "
            "nuscenes, kitti, kitti360, nuplan, physicalai, phenikaa, standard"
        )
    if args.cameras is not None:
        CAMERA_LIST = args.cameras
    if CAMERA_LIST is None:
        raise ValueError(f"dataset {args.dataset} cần --cameras (chỉ số camera pinhole)")

    if args.scene_ids is not None:
        scene_ids_list = args.scene_ids
    elif args.split_file is not None:
        # parse the split file
        split_file = open(args.split_file, "r").readlines()[1:]
        try:
            # Waymo, Pandaset, Argoverse, NuScenes
            scene_ids_list = [int(line.strip().split(",")[0]) for line in split_file]
        except:
            # KITTI, PhysicalAI
            scene_ids_list = [line.strip().split(",")[0].split(" ")[0] for line in split_file]
    else:
        scene_ids_list = np.arange(args.start_idx, args.start_idx + args.num_scenes)
    
    for scene_id in scene_ids_list:
        try:
            scene_dir = f'{args.data_root}/{str(scene_id).zfill(3)}'
            extract_humanpose(
                scene_dir=scene_dir,
                projection_fn=project_human_boxes,
                camera_list=CAMERA_LIST,
                save_temp=args.save_temp,
                verbose=args.verbose,
                fps=args.fps
            )
            logger.info(f"Finished processing scene {scene_id}")
        except Exception as e:
            logger.error(f"Error processing scene {scene_id}: {e}")
            continue