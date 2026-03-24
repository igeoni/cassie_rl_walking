from baselines.common import tf_util as U
import tensorflow as tf
from rlenv.cassie_env import CassieEnv
import ppo.policies as policies
from configs.env_config import config_play
from configs.defaults import ROOT_PATH

# to ignore specific deprecation warnings
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
import argparse

import rospy
from sensor_msgs.msg import JointState

model_folder = ROOT_PATH + "/ckpts/"

def get_args():
    parser = argparse.ArgumentParser(description="testing_setup")

    parser.add_argument(
        "--test_model", type=str, default=None, help="checkpoint to test (default None)"
    )
    parser.add_argument(
        "--test_episode_len", type=int, default=20000, help="episode length to test -- can be longer than the env episode length"
    )
    args = parser.parse_args()

    return args


args = get_args()
# model name to test
test_model = args.test_model
test_episode_len = args.test_episode_len

def publish_joint_states(pub, names, pos, vel):
    msg = JointState()
    msg.header.stamp = rospy.Time.now()
    msg.name = names
    msg.position = list(pos)
    msg.velocity = list(vel)
    pub.publish(msg)


def main():
    """
    restore latest model from ckpt
    """
    rospy.init_node("cassie_joint_state_pub", anonymous=True)
    joint_pub = rospy.Publisher("/joint_states", JointState, queue_size=10)
    
    env = CassieEnv(config=config_play)
    model_dir = model_folder + test_model
    latest_checkpoint = tf.train.latest_checkpoint(model_dir)
    model_path = latest_checkpoint
    config = tf.ConfigProto(device_count={"GPU": 0})

    ob_space_pol = env.observation_space_pol
    ac_space = env.action_space
    ob_space_vf = env.observation_space_vf
    ob_space_pol_cnn = env.observation_space_pol_cnn
    pi = policies.MLPCNNPolicy(
        name="pi",
        ob_space_vf=ob_space_vf,
        ob_space_pol=ob_space_pol,
        ob_space_pol_cnn=ob_space_pol_cnn,
        ac_space=ac_space,
        hid_size=512,
        num_hid_layers=2,
    )

    U.make_session(config=config)
    U.load_state(model_path)

    draw_state = env.render()
    while draw_state and not rospy.is_shutdown():
        obs_vf, obs_pol = env.reset()
        for _ in range(test_episode_len):
            if rospy.is_shutdown():
                break
            if not env.vis.ispaused():
                ac = pi.act(stochastic=False, ob_vf=obs_vf, ob_pol=obs_pol)[0]
                obs_vf, obs_pol, reward, done, info = env.step(ac)
                joint_pos, joint_vel = env.get_joint_states()
                joint_names = [f"joint_{i}" for i in range(10)]
                publish_joint_states(joint_pub, joint_names, joint_pos, joint_vel)
                print("joint_pos:", joint_pos)
                print("joint_vel:", joint_vel)
                
                draw_state = env.render()
                if done:
                    env.reset()
                    break
            else:
                while env.vis.ispaused() and draw_state:
                    draw_state = env.render()



if __name__ == "__main__":
    main()
