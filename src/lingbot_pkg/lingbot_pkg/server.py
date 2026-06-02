import asyncio
import threading
import cv2
import torch
import numpy as np
import viser
from PIL import Image as PILImage
import websockets

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

# Model geometric and structural helper libraries
from lingbot_map.models.gct_stream import GCTStream
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
from lingbot_map.utils.geometry import closed_form_inverse_se3_general

# --- CONFIGURATION VARIABLES ---
LOCAL_MODE = False  # Set False for Jetson->PC Client/Server Mode. Set True for Desktop-only execution.
MODEL_PATH = "/mnt/ext-vol/mkim56/lingbot-map/lingbot-map-long.pt"
JETSON_IP = "localhost"   # Use 'localhost' if tunneling via SSH, otherwise specify Jetson's LAN IP
WEBSOCKET_PORT = 8765
VISER_PORT = 8080

NUM_SCALE_FRAMES = 8
IMAGE_SIZE = 518
PATCH_SIZE = 14
DOWNSAMPLE_STRIDE = 8     # Stride factor for visualizer point cloud density filtering

class PCMappingServer(Node):
    def __init__(self):
        super().__init__('pc_mapping_server')
        
        # Hardware Detection & Mixed Precision Allocations
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            self.dtype = torch.bfloat16  # Optimized execution pattern for modern compute architectures
        elif torch.cuda.is_available():
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32

        # Core State Tracking Buffers
        self.frame_buffer = []
        self.is_initialized = False
        self.frame_idx = 0
        
        # Load the model and initialize Viser 3D engine context
        self.model = self.load_lingbot_model()
        self.server = viser.ViserServer(port=VISER_PORT)
        
        # Native ROS2 configuration used ONLY if LOCAL_MODE = True
        if LOCAL_MODE:
            self.subscription = self.create_subscription(
                CompressedImage,
                '/zed/zed_node/left/image_rect_color/compressed',
                self.local_ros2_callback,
                rclpy.qos.qos_profile_sensor_data
            )
            self.get_logger().info("Operating in LOCAL_MODE. Subscribed to local desktop ROS2 topics directly.")

    def load_lingbot_model(self):
        self.get_logger().info(f"Targeting Processing Hardware Context: {self.device} ({self.dtype})")
        model = GCTStream(
            img_size=IMAGE_SIZE,
            patch_size=PATCH_SIZE,
            enable_3d_rope=True,
            max_frame_num=1024,
            kv_cache_sliding_window=64,
            kv_cache_scale_frames=NUM_SCALE_FRAMES,
            use_sdpa=True,
            camera_num_iterations=4
        )
        
        ckpt = torch.load(MODEL_PATH, map_location=self.device, weights_only=False)
        state_dict = ckpt.get("model", ckpt)
        model.load_state_dict(state_dict, strict=False)
        model.to(self.device).eval()
        
        if self.dtype != torch.float32 and getattr(model, "aggregator", None) is not None:
            model.aggregator = model.aggregator.to(dtype=self.dtype)
            
        return model




    def process_frame(self, jpeg_bytes):
        """Converts incoming JPEG bytes, processes through the model pipeline, and updates the viewer."""
        # Decompress standard JPEG bytes back into raw NumPy array matrices
        np_arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        cv_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if cv_img is None:
            return
            
        cv_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        
        # Format images exactly to model expectations
        pil_img = PILImage.fromarray(cv_rgb).resize((IMAGE_SIZE, IMAGE_SIZE))
        img_tensor = torch.from_numpy(np.array(pil_img)).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.to(self.device).unsqueeze(0).unsqueeze(0) # Dimensions: [B=1, T=1, C=3, H, W]
        
        if self.dtype != torch.float32:
            img_tensor = img_tensor.to(self.dtype)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self.dtype):
            # Phase 1: Tracking Setup (Wait until baseline buffer size requirement is met)
            if not self.is_initialized:
                self.frame_buffer.append(img_tensor)
                self.get_logger().info(f"Buffering initialization sequence frames: {len(self.frame_buffer)}/{NUM_SCALE_FRAMES}")
                
                if len(self.frame_buffer) == NUM_SCALE_FRAMES:
                    init_batch = torch.cat(self.frame_buffer, dim=1)
                    self.model.clean_kv_cache()
                    preds = self.model.forward(
                        init_batch,
                        num_frame_for_scale=NUM_SCALE_FRAMES,
                        num_frame_per_block=NUM_SCALE_FRAMES,
                        causal_inference=True
                    )
                    self.is_initialized = True
                    self.get_logger().info("Initialization phase complete. Core paged KV cache active.")
                    self.update_viser_scene(preds, np.array(pil_img))
                return

            # Phase 2: Active Cache Stream Update Mode
            preds = self.model.forward(
                img_tensor,
                num_frame_for_scale=NUM_SCALE_FRAMES,
                num_frame_per_block=1,
                causal_inference=True
            )
            
            self.frame_idx += 1
            self.update_viser_scene(preds, np.array(pil_img))




    def update_visri_scene(self, preds, raw_image_np):
        """Calculates transformations and renders geometric point clouds to the interactive scene."""
        extrinsic, intrinsic = pose_encoding_to_extri_intri(preds["pose_enc"], (IMAGE_SIZE, IMAGE_SIZE))
        
        extrinsic_4x4 = torch.eye(4, device=extrinsic.device, dtype=extrinsic.dtype)
        extrinsic_4x4[:3, :4] = extrinsic[0, -1]
        extrinsic_4x4 = closed_form_inverse_se3_general(extrinsic_4x4.unsqueeze(0))[0]
        
        # Flatten internal structural matrices into linear spatial components
        points = preds["world_points"][0, -1].cpu().numpy().reshape(-1, 3)
        colors = raw_image_np.reshape(-1, 3) / 255.0
        
        fov_y = 2 * np.arctan(IMAGE_SIZE / (2 * intrinsic[0, -1, 0, 0].item()))
        wxyz_quat = viser.transforms.Quaternion.from_matrix(extrinsic_4x4[:3, :3].cpu().numpy()).wxyz
        position_vec = extrinsic_4x4[:3, 3].cpu().numpy()
        
        # Append interactive 3D elements dynamically into browser visualizer threads
        self.server.add_camera_frustum(
            f"/trajectory/frame_{self.frame_idx}",
            fov=fov_y,
            aspect=1.0,
            scale=0.08,
            wxyz=wxyz_quat,
            position=position_vec,
        )
        
        self.server.add_point_cloud(
            f"/spatial_map/cloud_{self.frame_idx}",
            points=points[::DOWNSAMPLE_STRIDE],
            colors=colors[::DOWNSAMPLE_STRIDE],
            point_size=0.004
        )

    def local_ros2_callback(self, msg):
        """Callback used only when LOCAL_MODE is enabled."""
        self.process_frame(bytes(msg.data))



async def network_receive_loop(node):
    """Asynchronous WebSocket client loop that handles network stream framing."""
    uri = f"ws://{JETSON_IP}:{WEBSOCKET_PORT}"
    while rclpy.ok():
        try:
            node.get_logger().info(f"Connecting to Jetson stream endpoint: {uri}...")
            async with websockets.connect(uri, max_size=2**24) as websocket:
                node.get_logger().info("Stream link established with Jetson.")
                async for payload in websocket:
                    node.process_frame(payload)
        except (websockets.exceptions.ConnectionClosed, OSError) as e:
            node.get_logger().warn(f"Network interface drop detected: {e}. Retrying connection in 3s...")
            await asyncio.sleep(3.0)



def main():
    rclpy.init()
    node = PCMappingServer()

    if LOCAL_MODE:
        # Standard synchronous spin path for self-contained processing deployments
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy_node()
            rclpy.shutdown()
    else:
        # Spin ROS2 executor inside a background thread so the async network logic can run on the main thread
        ros_thread = threading.Thread(target=lambda: rclpy.spin(node), daemon=True)
        ros_thread.start()

        try:
            asyncio.run(network_receive_loop(node))
        except KeyboardInterrupt:
            print("\nPC Mapping Server shut down manually.")
        finally:
            node.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()