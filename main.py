import argparse
import os

from badminton_analysis.system import BadmintonAnalysisSystem, load_runtime_dependencies



def main():
    parser = argparse.ArgumentParser(description='羽毛球比赛视频分析系统')
    parser.add_argument('--video-path', default='videos/demo1.mp4', type=str, help='输入视频文件路径')
    parser.add_argument('--template-path', default='templates/demo1.png', type=str, help='球场模板图像路径；不提供时会弹出文件选择框')
    parser.add_argument('--output-dir', default=None, type=str, help='输出目录，默认 outputs/<视频文件名>')
    parser.add_argument('--ball-model', default='weights/yolo11s-ball.pt', type=str, help='YOLO 羽毛球检测模型路径')
    parser.add_argument('--pose-family', default='yolo-pose', choices=['rtmpose', 'rtmo', 'yolo-pose', 'yolo-topdown'], help='姿态模型族')
    parser.add_argument('--pose-mode', default='balanced', choices=['lightweight', 'balanced', 'performance'], help='RTMPose / RTMO 模型档位')
    parser.add_argument('--yolo-pose-model', default='weights/yolo11n-pose.pt', type=str, help='YOLO pose 模型路径或模型名')
    parser.add_argument('--person-detector-model', default='weights/yolo11m.pt', type=str, help='Top-down人物检测模型路径或模型名')
    parser.add_argument('--topdown-pose-imgsz', type=int, default=640, help='Top-down单人框姿态输入尺寸')
    parser.add_argument('--topdown-max-candidates', type=int, default=12, help='每帧最多运行姿态估计的人物候选数')
    parser.add_argument('--pose-roi', choices=['true', 'false'], default='true', help='是否显示姿态检测 ROI 框，默认 true')
    parser.add_argument('--display', choices=['true', 'false'], default='true', help='是否显示视频窗口，默认 true')
    parser.add_argument('--skeletons', choices=['true', 'false'], default='true', help='是否显示人体骨架，默认 true')
    parser.add_argument('--player-trajectories', choices=['true', 'false'], default='true', help='是否显示球员轨迹，默认 true')
    parser.add_argument('--court-trajectory', choices=['true', 'false'], default='true', help='是否显示球场轨迹，默认 true')
    parser.add_argument('--shuttlecock-trajectory', choices=['true', 'false'], default='true', help='是否显示羽毛球轨迹，默认 true')
    parser.add_argument('--player-stats', choices=['true', 'false'], default='true', help='是否显示球员统计信息，默认 true')
    parser.add_argument('--save-images', action='store_true', default=False, help='保存处理后的图像')
    parser.add_argument('--performance-stats', action='store_true', default=True, help='显示性能统计信息')
    parser.add_argument('--visualize-positions', choices=['true', 'false'], default='false', help='旧版位置图开关，默认关闭')
    parser.add_argument('--audio', choices=['true', 'false'], default='true', help='是否保留原视频音频，默认 true')
    parser.add_argument('--language', default='zh', choices=['zh', 'en'], help='选择界面语言 (zh/en)')
    parser.add_argument('--analysis-mode', default='full', choices=['full', 'players', 'shuttle'],
                        help='分析模式：完整、仅人物或仅羽毛球')
    parser.add_argument('--detections-name', default='detections.jsonl', help='逐帧 JSONL 输出文件名')
    parser.add_argument('--write-video', choices=['true', 'false'], default='true', help='是否生成标注视频')
    parser.add_argument('--court-match-threshold', type=float, default=0.75,
                        help='球场画面模板匹配阈值，智能分析会自动调整')
    parser.add_argument('--court-filter-margin', type=float, default=0.75,
                        help='球员脚点允许超出球场的米制容差')
    parser.add_argument('--pose-confidence', type=float, default=0.25, help='YOLO Pose 检测置信度')
    parser.add_argument('--pose-imgsz', type=int, default=640, help='YOLO Pose 推理输入尺寸')
    parser.add_argument('--pose-tracking', choices=['true', 'false'], default='false', help='启用持久多目标Track ID')
    args = parser.parse_args()

    load_runtime_dependencies()

    system = BadmintonAnalysisSystem(
        args.video_path,
        show_display=args.display == 'true',
        show_skeletons=args.skeletons == 'true',
        show_player_trajectories=args.player_trajectories == 'true',
        show_court_trajectory=args.court_trajectory == 'true',
        show_shuttlecock_trajectory=args.shuttlecock_trajectory == 'true',
        show_player_stats=args.player_stats == 'true',
        show_performance_stats=args.performance_stats,
        save_images=args.save_images,
        language=args.language,
        output_dir=args.output_dir,
        ball_model_path=args.ball_model,
        template_path=args.template_path,
        pose_mode=args.pose_mode,
        pose_family=args.pose_family,
        yolo_pose_model=args.yolo_pose_model,
        show_pose_roi=args.pose_roi == 'true',
        analysis_mode=args.analysis_mode,
        detections_filename=args.detections_name,
        write_video=args.write_video == 'true',
        court_match_threshold=args.court_match_threshold,
        court_filter_margin=args.court_filter_margin,
        pose_confidence=args.pose_confidence,
        pose_imgsz=args.pose_imgsz,
        pose_tracking=args.pose_tracking == 'true',
        person_detector_model=args.person_detector_model,
        topdown_pose_imgsz=args.topdown_pose_imgsz,
        topdown_max_candidates=args.topdown_max_candidates,
    )

    system.keep_audio = args.audio == 'true'
    system.process_video()

    if args.visualize_positions == 'true' and args.analysis_mode != 'shuttle':
        if args.language == 'en':
            from badminton_analysis.visualization.player_positions_en import analyze_player_positions
        else:
            from badminton_analysis.visualization.player_positions_zh import analyze_player_positions
        print("\n开始生成球员位置可视化...")
        analyze_player_positions(system.detections_path, os.path.join(system.save_dir, 'position_visualizations'), fps=system.fps)
        print("球员位置可视化完成")

if __name__ == "__main__":
    main()
