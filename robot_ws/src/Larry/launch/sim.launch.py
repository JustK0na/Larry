import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import xacro

def generate_launch_description():
    pkg_name = 'Larry'
    pkg_share = get_package_share_directory(pkg_name)

    models_dir = os.path.join(pkg_share, 'models')
    existing_gz_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    gz_resource_path = f"{models_dir}:{existing_gz_path}" if existing_gz_path else models_dir
    set_gz_resource_path = SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', gz_resource_path)

    # --- Wybór modelu robota (zakomentuj/odkomentuj aby przełączyć) ---
    # xacro_file = os.path.join(pkg_share, 'urdf', 'larry_bot_1x.urdf.xacro')  # oryginalny 1x (na parking.sdf użyj -z 0.15)
    xacro_file = os.path.join(pkg_share, 'urdf', 'larry_bot.urdf.xacro')       # powiększony 4.5x z wbudowaną kamerą
    robot_desc = xacro.process_file(xacro_file).toxml()

    # --- Wybór świata i punktu startowego (zakomentuj/odkomentuj aby przełączyć) ---
    # world_file = os.path.join(pkg_share, 'worlds', 'parking.sdf')
    # spawn_args = ['-name', 'larry', '-string', robot_desc, '-x', '0.0', '-y', '0.0', '-z', '0.675', '-Y', '0.0']  # dla 1x: -z 0.15

    world_file = os.path.join(pkg_share, 'worlds', 'simple_city_harmonic.sdf')
    spawn_args = ['-name', 'larry', '-string', robot_desc, '-x', '45.0', '-y', '-18.0', '-z', '5.685', '-Y', '1.57']

    # Wywołanie domyślnego skryptu startowego Gazebo
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        # Flaga -r uruchamia symulację od razu (bez pauzy)
        launch_arguments={'gz_args': f'-r {world_file}'}.items()
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=spawn_args,
        output='screen'
    )
    ros_gz_bridge = Node (
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            # Zegar (Gazebo -> ROS 2)
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            # Prędkość (ROS 2 -> Gazebo)
            '/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
            # Odometria (Gazebo -> ROS 2)
            '/model/larry/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            '/model/larry/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
        ],
        remappings=[
            # Zmiana długiej nazwy z Gazebo na standardowe /odom w ROS 2
            ('/model/larry/odometry', '/odom'),
            ('/model/larry/tf', '/tf'),
        ],
        output='screen'
    )
    robot_driver = Node(
        package='Larry',
        executable='robot_driver.py',
        name='motor_controller_node',
        parameters=[{'use_sim_time': True}],
        output='screen'
    )

    return LaunchDescription([
        set_gz_resource_path,
        gazebo,
        spawn_robot,
        ros_gz_bridge,
        robot_driver
    ])
#gemini generated
