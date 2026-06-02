import asyncio
import threading
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import websockets

# --- CONFIGURATION VARIABLES ---
ZED_COMPRESSED_TOPIC = '/zed/zed_node/left/image_rect_color/compressed'
WEBSOCKET_HOST = '0.0.0.0'  # Listen on all local interfaces
WEBSOCKET_PORT = 8765

class JetsonBridgeNode(Node):
    def __init__(self, loop):
        super().__init__('jetson_bridge_node')
        self.loop = loop
        self.connected_clients = set()
        
        # Subscribe to pre-compressed JPEG images from the ZED driver
        self.subscription = self.create_subscription(
            CompressedImage,
            ZED_COMPRESSED_TOPIC,
            self.image_callback,
            rclpy.qos.qos_profile_sensor_data  # Best-effort QoS for live video
        )
        self.get_logger().info(f"Subscribed to local topic: {ZED_COMPRESSED_TOPIC}")

    def image_callback(self, msg):
        if not self.connected_clients:
            return
            
        # Extract raw JPEG binary payload bytes directly
        jpeg_bytes = bytes(msg.data)
        
        # Thread-safe dispatch of data into the active asyncio event loop
        asyncio.run_coroutine_threadsafe(
            self.broadcast_to_clients(jpeg_bytes), 
            self.loop
        )

    async def broadcast_to_clients(self, data):
        if self.connected_clients:
            # Broadcast frame concurrently to all connected listeners
            await asyncio.gather(
                *[client.send(data) for client in self.connected_clients],
                return_exceptions=True
            )

    async def handler(self, websocket):
        self.get_logger().info("PC Server connected to Jetson WebSocket stream.")
        self.connected_clients.add(websocket)
        try:
            async for _ in websocket:
                pass  # Keep connection open; expect incoming data from camera only
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.connected_clients.remove(websocket)
            self.get_logger().info("PC Server disconnected.")

async def main_async():
    # Setup ROS2 execution context in a background dedicated companion thread
    rclpy.init()
    loop = asyncio.get_running_loop()
    node = JetsonBridgeNode(loop)
    
    ros_thread = threading.Thread(target=lambda: rclpy.spin(node), daemon=True)
    ros_thread.start()
    
    # Start the asynchronous WebSocket server distribution pipeline
    async with websockets.serve(node.handler, WEBSOCKET_HOST, WEBSOCKET_PORT):
        print(f"Jetson bridge online. WebSocket server operating on port {WEBSOCKET_PORT}...")
        await asyncio.Future()  # Run forever

    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\nJetson bridge shut down manually.")