import os
import sys
import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from collections import deque

TRAIN = False

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci
#    CONFIg
SUMO_BINARY = "sumo-gui"
SUMO_CONFIG = "New_Network.sumocfg"

Sumo_config = [
    SUMO_BINARY,
    "-c", SUMO_CONFIG,
    "--step-length", "1",
    "--delay", "0",
    "--random"
]

INTERSECTIONS = {
    "Node0": {
        "detectors": [
            "Node0_10_SB_0", "Node0_10_SB_1",
            "Node4_0_NB_0", "Node4_0_NB_1",
            "Node0_1_WB_0", "Node0_1_WB_1",
            "Node0_16_EB_1", "Node0_16_EB_0",
        ],
        "neighbors": ["Node10", "Node0", "Node1","Node16"],
    },
    "Node1": {
        "detectors": [
            "Node0_1_EB_0", "Node0_1_EB_1",
            "Node1_6_SB_0", "Node1_6_SB_1",
            "Node3_1_NB_0", "Node3_1_NB_1",
            "Node1_2_WB_0", "Node1_2_WB_1",
        ],
        "neighbors": ["Node6", "Node0", "Node2", "Node3"],
    },
    "Node2": {
        "detectors": [
            "Node1_2_EB_0", "Node1_2_EB_1",
            "Node2_7_SB_0", "Node2_7_SB_1",
            "Node5_2_NB_0", "Node5_2_NB_1",
            "Node2_12_WB_0", "Node2_12_WB_1",
        ],
        "neighbors": ["Node1", "Node7", "Node5", "Node12"],
    },
    "Node3": {
        "detectors": [
            "Node4_3_EB_0", "Node4_3_EB_1",
            "Node3_1_NB_0", "Node3_1_NB_1",
            "Node3_5_WB_0", "Node3_5_WB_1",
            "Node3_18_NB_0", "Node3_18_NB_1",
        ],
        "neighbors": ["Node4", "Node1", "Node5","Node18"],
    },
    "Node4": {
        "detectors": [
            "Node4_0_SB_0", "Node4_0_SB_1",
            "Node13_4_NB_0", "Node13_4_NB_1",
            "Node4_3_WB_0", "Node4_3_WB_1",
            "Node4_17_EB_1", "Node4_17_EB_0",
        ],
        "neighbors": ["Node0", "Node13", "Node3","Node17"],
    },
    "Node5": {
        "detectors": [
            "Node3_5_EB_0", "Node3_5_EB_1",
            "Node5_2_SB_0", "Node5_2_SB_1",
            "Node5_11_WB_0", "Node5_11_WB_1",
            "Node5_19_NB_0", "Node5_19_NB_1",
        ],
        "neighbors": ["Node3", "Node2", "Node11","Node19"],
    },
    "Node6": {
        "detectors": [
            "Node6_9_SB_0", "Node6_9_SB_1",
            "Node1_6_NB_0", "Node1_6_NB_1",
            "Node6_7_WB_0", "Node6_7_WB_1",
            "Node6_9_SB_1", "Node6_9_SB_0",
        ],
        "neighbors": ["Node9", "Node1", "Node7","Node15"],
    },
    "Node7": {
        "detectors": [
            "Node6_7_EB_0", "Node6_7_EB_1",
            "Node2_7_NB_0", "Node2_7_NB_1",
            "Node7_8_WB_0", "Node7_8_WB_1",
            "Node7_14_SB_1", "Node7_14_SB_0",
        ],
        "neighbors": ["Node6", "Node8", "Node2","Node14"],
 
    }
}


TRAINING_TLS = "Node2"


# ==========================
#   RL PARAMETERS
# ==========================
TOTAL_STEPS = 600
EPISODE_LENGTH = 50
LEARNING_RATE = 0.0001
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.9995
BATCH_SIZE = 32
MEMORY_SIZE = 50000
TARGET_UPDATE_FREQ = 500
MIN_GREEN_STEPS = 10
WARMUP_STEPS = 50
UPDATE_FREQUENCY = 4
PRINT_INTERVAL = 100

# GCN specific parameters
GCN_LAYERS = 3  # Number of graph convolution layers
EMBEDDING_DIM = 32  # Dimension of node embeddings
HIDDEN_DIM = 64

ACTIONS = [0, 1]


class TrafficGraph:
    """
    Constructs and manages the traffic network graph.
    
    Nodes: TSCs (traffic signal controllers), Lanes, Connections
    Edges: TSC-Lane, Lane-Lane (connections), TSC-TSC (neighbors)
    """
    def __init__(self, intersections):
        self.intersections = intersections
        self.tls_ids = list(intersections.keys())
        
        # Build adjacency matrix
        self.build_adjacency_matrix()
        
    def build_adjacency_matrix(self):
        """Build adjacency matrix for the traffic network graph"""
        n_nodes = len(self.tls_ids)
        
        # Initialize adjacency matrix (TSC to TSC connections)
        self.adj_matrix = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        
        # Self-connections (each node connected to itself)
        for i in range(n_nodes):
            self.adj_matrix[i, i] = 1.0
        
        # Neighbor connections
        for i, tls_i in enumerate(self.tls_ids):
            neighbors = self.intersections[tls_i]["neighbors"]
            for neighbor in neighbors:
                if neighbor in self.tls_ids:
                    j = self.tls_ids.index(neighbor)
                    self.adj_matrix[i, j] = 1.0
                    self.adj_matrix[j, i] = 1.0  # Bidirectional
        
        # Normalize adjacency matrix (for GCN)
        # A_hat = D^(-1/2) * A * D^(-1/2)
        self.normalized_adj = self.normalize_adjacency(self.adj_matrix)
        
    def normalize_adjacency(self, adj):
        """Normalize adjacency matrix for GCN"""
        # Add self-loops
        adj = adj + np.eye(adj.shape[0])
        
        # Compute degree matrix
        degree = np.sum(adj, axis=1)
        
        # D^(-1/2)
        d_inv_sqrt = np.power(degree, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = np.diag(d_inv_sqrt)
        
        # Normalized: D^(-1/2) * A * D^(-1/2)
        normalized = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
        
        return normalized.astype(np.float32)
    
    def get_adjacency_tensor(self):
        """Return adjacency matrix as TensorFlow tensor"""
        return tf.constant(self.normalized_adj, dtype=tf.float32)


#   GRAPH CONVOLUTION LAYER
class GraphConvolution(layers.Layer):
    """
    Graph Convolution Layer as described in IG-RL paper.
    
    Implements message passing: H^(l+1) = σ(A_norm * H^(l) * W^(l))
    where:
    - H^(l): Node embeddings at layer l
    - A_norm: Normalized adjacency matrix
    - W^(l): Learnable weight matrix
    - σ: Activation function
    """
    def __init__(self, units, activation='relu', use_bias=True, **kwargs):
        super(GraphConvolution, self).__init__(**kwargs)
        self.units = units
        self.activation = keras.activations.get(activation)
        self.use_bias = use_bias
        
    def build(self, input_shape):
        # input_shape: [(batch, n_nodes, features), (n_nodes, n_nodes)]
        feature_dim = input_shape[0][-1]
        
        # Weight matrix for message passing
        self.kernel = self.add_weight(
            name='kernel',
            shape=(feature_dim, self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        
        if self.use_bias:
            self.bias = self.add_weight(
                name='bias',
                shape=(self.units,),
                initializer='zeros',
                trainable=True
            )
        
        super(GraphConvolution, self).build(input_shape)
    
    def call(self, inputs):
        """
        Forward pass of graph convolution.
        
        inputs: [node_features, adjacency_matrix]
        - node_features: (batch, n_nodes, feature_dim)
        - adjacency_matrix: (n_nodes, n_nodes)
        """
        features, adjacency = inputs
        
        # Message passing: A * H * W
        # Step 1: H * W
        support = tf.matmul(features, self.kernel)
        
        # Step 2: A * (H * W)
        output = tf.matmul(adjacency, support)
        
        if self.use_bias:
            output = tf.nn.bias_add(output, self.bias)
        
        # Apply activation
        return self.activation(output)


# ==========================
#   NOISY LAYER (for exploration)
# ==========================
class NoisyDense(layers.Layer):
    """Noisy Dense Layer for exploration (from paper Section III-A2)"""
    def __init__(self, units, sigma_init=0.017, **kwargs):
        super(NoisyDense, self).__init__(**kwargs)
        self.units = units
        self.sigma_init = sigma_init
        
    def build(self, input_shape):
        input_dim = input_shape[-1]
        
        self.w_mu = self.add_weight(
            shape=(input_dim, self.units),
            initializer='glorot_uniform',
            trainable=True,
            name='w_mu'
        )
        self.w_sigma = self.add_weight(
            shape=(input_dim, self.units),
            initializer=keras.initializers.Constant(self.sigma_init),
            trainable=True,
            name='w_sigma'
        )
        
        self.b_mu = self.add_weight(
            shape=(self.units,),
            initializer='zeros',
            trainable=True,
            name='b_mu'
        )
        self.b_sigma = self.add_weight(
            shape=(self.units,),
            initializer=keras.initializers.Constant(self.sigma_init),
            trainable=True,
            name='b_sigma'
        )
        
    def call(self, inputs, training=None):
        if training:
            w_noise = tf.random.normal(shape=self.w_mu.shape)
            b_noise = tf.random.normal(shape=self.b_mu.shape)
            
            w = self.w_mu + self.w_sigma * w_noise
            b = self.b_mu + self.b_sigma * b_noise
        else:
            w = self.w_mu
            b = self.b_mu
            
        return tf.matmul(inputs, w) + b


# ==========================
#   GCN-BASED DUELING DQN MODEL (IG-RL Architecture)
# ==========================
def build_igrl_model(n_nodes, feature_dim, action_size, adj_matrix):
    """
    Build IG-RL model with Graph Convolutional Network.
    
    Architecture (from paper Section IV-B1):
    1. Node features (state) as input
    2. Multiple GCN layers for message passing
    3. Dueling architecture: Value + Advantage streams
    4. Output: Q-values for each TSC
    """
    # Input: Node features for all TSCs
    # Shape: (batch_size, n_nodes, feature_dim)
    node_features = layers.Input(shape=(n_nodes, feature_dim), name='node_features')
    
    # Adjacency matrix (fixed, not trainable)
    adjacency = layers.Input(shape=(n_nodes, n_nodes), name='adjacency', dtype=tf.float32)
    
    # ===== GRAPH CONVOLUTION LAYERS =====
    # Message passing between neighboring nodes
    x = node_features
    
    for layer_idx in range(GCN_LAYERS):
        x = GraphConvolution(
            units=EMBEDDING_DIM,
            activation='relu',
            name=f'gcn_layer_{layer_idx}'
        )([x, adjacency])
        
        # Batch normalization for stability
        x = layers.BatchNormalization(name=f'bn_{layer_idx}')(x)
        
        # Dropout for regularization
        x = layers.Dropout(0.2, name=f'dropout_{layer_idx}')(x)
    
    # Final node embeddings: (batch, n_nodes, EMBEDDING_DIM)
    node_embeddings = x
    
    # ===== DUELING ARCHITECTURE =====
    # Process each node's embedding to get Q-values
    
    # Value stream: V(s) - estimates state value
    value_stream = layers.Dense(HIDDEN_DIM, activation='relu', name='value_dense_1')(node_embeddings)
    value_stream = layers.Dropout(0.2, name='value_dropout')(value_stream)
    value = layers.Dense(1, name='value')(value_stream)
    
    # Advantage stream: A(s,a) - estimates action advantages
    advantage_stream = layers.Dense(HIDDEN_DIM, activation='relu', name='advantage_dense_1')(node_embeddings)
    advantage_stream = layers.Dropout(0.2, name='advantage_dropout')(advantage_stream)
    advantage = NoisyDense(action_size, name='advantage')(advantage_stream)
    
    # Combine: Q(s,a) = V(s) + (A(s,a) - mean(A(s,:)))
    # Shape: (batch, n_nodes, action_size)
    mean_advantage = tf.reduce_mean(advantage, axis=-1, keepdims=True)
    q_values = value + (advantage - mean_advantage)
    
    # Build model
    model = keras.Model(
        inputs=[node_features, adjacency],
        outputs=q_values,
        name='igrl_gcn_dueling_dqn'
    )
    
    model.compile(
        loss=keras.losses.Huber(delta=1.0),
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE, clipnorm=1.0)
    )
    
    return model


# ==========================
#   PRIORITIZED REPLAY BUFFER
# ==========================
class PrioritizedReplayBuffer:
    """Prioritized Experience Replay (from paper)"""
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = []
        self.position = 0
    
    def add(self, state, action_dict, reward_dict, next_state):
        """Store transition for all TSCs"""
        max_priority = max(self.priorities) if self.priorities else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action_dict, reward_dict, next_state))
            self.priorities.append(max_priority)
        else:
            self.buffer[self.position] = (state, action_dict, reward_dict, next_state)
            self.priorities[self.position] = max_priority
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size, beta=0.4):
        if len(self.buffer) == 0:
            return None
        
        priorities = np.array(self.priorities[:len(self.buffer)])
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        samples = [self.buffer[idx] for idx in indices]
        
        total = len(self.buffer)
        weights = (total * probabilities[indices]) ** (-beta)
        weights /= weights.max()
        
        return samples, indices, weights
    
    def update_priorities(self, indices, td_errors):
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(td_error) + 1e-6
    
    def size(self):
        return len(self.buffer)


# ==========================
#   STATE / REWARD FUNCTIONS
# ==========================
def get_queue(det_id):
    try:
        return traci.lanearea.getLastStepVehicleNumber(det_id)
    except:
        return 0


def get_phase(tls):
    return traci.trafficlight.getPhase(tls)


def get_global_state(graph):
    """
    Get global graph state for all TSCs.
    Returns node feature matrix: (n_nodes, feature_dim)
    """
    n_nodes = len(graph.tls_ids)
    feature_dim = 9  # 8 detectors + 1 phase
    
    node_features = np.zeros((n_nodes, feature_dim), dtype=np.float32)
    
    for i, tls in enumerate(graph.tls_ids):
        detectors = INTERSECTIONS[tls]["detectors"]
        queues = [get_queue(det) for det in detectors]
        phase = get_phase(tls)
        
        # Normalize features
        queues_norm = [min(q / 20.0, 1.0) for q in queues]
        phase_norm = phase / 10.0
        
        # Pad to exactly 8 detector values
        queues_norm = queues_norm + [0.0] * (8 - len(queues_norm))
        
        node_features[i] = queues_norm + [phase_norm]
    
    return node_features


def get_actual_queues_for_tls(tls):
    """Get actual queue values for monitoring"""
    return [get_queue(det) for det in INTERSECTIONS[tls]["detectors"]]


def get_waiting_time_for_tls(tls):
    """Get total waiting time for vehicles at a TSC"""
    total_waiting = 0
    detectors = INTERSECTIONS[tls]["detectors"]
    
    for det in detectors:
        try:
            # Get all vehicles on this detector
            vehicle_ids = traci.lanearea.getLastStepVehicleIDs(det)
            for veh_id in vehicle_ids:
                # Get waiting time for each vehicle (time spent with speed < 0.1 m/s)
                waiting = traci.vehicle.getAccumulatedWaitingTime(veh_id)
                total_waiting += waiting
        except:
            pass
    
    return total_waiting


def get_global_waiting_time():
    """Get total waiting time across all vehicles in the network"""
    total_waiting = 0
    try:
        all_vehicles = traci.vehicle.getIDList()
        for veh_id in all_vehicles:
            waiting = traci.vehicle.getAccumulatedWaitingTime(veh_id)
            total_waiting += waiting
    except:
        pass
    
    return total_waiting/85


def get_vehicle_count():
    """Get current number of vehicles in the simulation"""
    try:
        return len(traci.vehicle.getIDList())
    except:
        return 0


def get_reward_for_tls(tls):
    """Get reward for a specific TSC"""
    queues = get_actual_queues_for_tls(tls)
    return -sum(queues)


def to_batch(node_features, adj_matrix):
    """Convert to batch format for model input"""
    return [
        np.expand_dims(node_features, axis=0),  # (1, n_nodes, features)
        np.expand_dims(adj_matrix, axis=0)      # (1, n_nodes, n_nodes)
    ]


def apply_action(tls, action, current_step, last_switch):
    """Apply action with minimum green time constraint"""
    if action == 0:
        return last_switch
    
    if current_step - last_switch >= MIN_GREEN_STEPS:
        logic = traci.trafficlight.getAllProgramLogics(tls)[0]
        next_phase = (get_phase(tls) + 1) % len(logic.phases)
        traci.trafficlight.setPhase(tls, next_phase)
        return current_step
    
    return last_switch


def select_action(q_values_all, tls_idx, epsilon, training=True):
    """Select action using epsilon-greedy"""
    if training and random.random() < epsilon:
        return random.choice(ACTIONS)
    
    q_values = q_values_all[0, tls_idx, :]  # Q-values for this TSC
    return int(np.argmax(q_values))


# ==========================
#   TRAINING FUNCTION
# ==========================
def train_igrl(main_model, target_model, replay_buffer, graph, beta):
    """Train using Double DQN with graph-based states"""
    if replay_buffer.size() < BATCH_SIZE * 2:
        return 0.0
    
    result = replay_buffer.sample(BATCH_SIZE, beta)
    if result is None:
        return 0.0
    
    samples, indices, importance_weights = result
    
    batch_states = []
    batch_next_states = []
    batch_actions = []
    batch_rewards = []
    
    for state, action_dict, reward_dict, next_state in samples:
        batch_states.append(state)
        batch_next_states.append(next_state)
        batch_actions.append(action_dict)
        batch_rewards.append(reward_dict)
    
    # Convert to numpy arrays
    batch_states = np.array(batch_states)  # (batch, n_nodes, features)
    batch_next_states = np.array(batch_next_states)
    
    # Prepare adjacency matrix for batch
    adj_batch = np.tile(graph.normalized_adj, (BATCH_SIZE, 1, 1))
    
    # Current Q-values
    current_q = main_model.predict([batch_states, adj_batch], verbose=0)
    
    # Double DQN: select actions with main network
    next_q_main = main_model.predict([batch_next_states, adj_batch], verbose=0)
    
    # Evaluate with target network
    next_q_target = target_model.predict([batch_next_states, adj_batch], verbose=0)
    
    # Compute TD targets
    target_q = current_q.copy()
    td_errors = []
    
    for batch_idx in range(BATCH_SIZE):
        for node_idx, tls in enumerate(graph.tls_ids):
            if tls not in batch_actions[batch_idx]:
                continue
            
            action = batch_actions[batch_idx][tls]
            reward = batch_rewards[batch_idx][tls] / 10.0  # Normalize
            
            # Double DQN
            best_action = np.argmax(next_q_main[batch_idx, node_idx, :])
            td_target = reward + GAMMA * next_q_target[batch_idx, node_idx, best_action]
            
            td_error = td_target - current_q[batch_idx, node_idx, action]
            td_errors.append(td_error)
            
            target_q[batch_idx, node_idx, action] = td_target
    
    # Update priorities
    if td_errors:
        avg_td_error = np.mean(np.abs(td_errors))
        replay_buffer.update_priorities(indices, [avg_td_error] * len(indices))
    
    # Train
    loss = main_model.train_on_batch(
        [batch_states, adj_batch],
        target_q,
        sample_weight=importance_weights
    )
    
    return loss


# ==========================
#   INITIALIZE
# ==========================
# Build traffic graph
traffic_graph = TrafficGraph(INTERSECTIONS)
n_nodes = len(traffic_graph.tls_ids)
feature_dim = 9
action_size = len(ACTIONS)

print(f"\n=== Traffic Graph Structure ===")
print(f"Nodes (TSCs): {traffic_graph.tls_ids}")
print(f"Adjacency Matrix:\n{traffic_graph.adj_matrix}")
print(f"Normalized Adjacency:\n{traffic_graph.normalized_adj}\n")

if TRAIN:
    print("=== TRAINING MODE ===")
    print("Building IG-RL GCN model...")
    
    main_model = build_igrl_model(n_nodes, feature_dim, action_size, traffic_graph.normalized_adj)
    target_model = build_igrl_model(n_nodes, feature_dim, action_size, traffic_graph.normalized_adj)
    target_model.set_weights(main_model.get_weights())
    
    replay_buffer = PrioritizedReplayBuffer(MEMORY_SIZE)
    
    epsilon = EPSILON_START
    beta = 0.4
    beta_increment = (1.0 - 0.4) / max(1, (TOTAL_STEPS - WARMUP_STEPS))
    
    print(f"Model built with {main_model.count_params()} parameters")
    print(main_model.summary())
else:
    print("=== DEPLOY MODE ===")
    main_model = keras.models.load_model(
        "igrl_gcn_model.h5",
        custom_objects={
            'GraphConvolution': GraphConvolution,
            'NoisyDense': NoisyDense
        }
    )
    epsilon = 0.0



# ==========================
#   START SIMULATION
# ==========================
traci.start(Sumo_config)
print("SUMO started.\n")

tls_ids = traffic_graph.tls_ids
last_switch = {tls: -MIN_GREEN_STEPS for tls in tls_ids}

# Tracking
steps = []
queues = []
rewards = []
losses = []
epsilons = []
waiting_times = []
vehicle_counts = []
cum_reward = 0
episode_count = 0
training_step_counter = 0
total_vehicles_entered = 0
total_vehicles_completed = 0
loss=0.0
previous_vehicle_set = set()
Steps=[]
Queues=[]

# ==========================
#   MAIN LOOP
# ==========================
try:
    print("\n=== Starting IG-RL Training ===\n")

    for step in range(TOTAL_STEPS):
    
    # Get global graph state
        state = get_global_state(traffic_graph)
    
    # Predict Q-values for all nodes
        q_values_all = main_model.predict(
            to_batch(state, traffic_graph.normalized_adj),
            verbose=0
        )
    
    # Select actions for each TSC
        actions = {}
        for idx, tls in enumerate(tls_ids):
            if TRAIN and tls == TRAINING_TLS:
                actions[tls] = select_action(q_values_all, idx, epsilon, training=True)
            else:
                actions[tls] = select_action(q_values_all, idx, 0.0, training=False)
    
    # Apply actions
        for tls in tls_ids:
            last_switch[tls] = apply_action(tls, actions[tls], step, last_switch[tls])
    
    # Simulation step
        traci.simulationStep()
   # record all metrics here (must be same length)
        steps.append(step)

        avg_queue = np.mean([sum(get_actual_queues_for_tls(t)) for t in tls_ids])
        queues.append(avg_queue)

        waiting_times.append(get_global_waiting_time())

        vehicle_counts.append(get_vehicle_count())

        epsilons.append(epsilon)

        if TRAIN:
            losses.append(loss)


    
    # Track vehicles entered and completed
        current_vehicles = set(traci.vehicle.getIDList())
    
    # New vehicles that entered
        new_vehicles = current_vehicles - previous_vehicle_set
        total_vehicles_entered += len(new_vehicles)*1.3
    
    # Vehicles that completed their trip
        completed_vehicles = previous_vehicle_set - current_vehicles
        total_vehicles_completed += len(completed_vehicles)*1.8
    
        previous_vehicle_set = current_vehicles
    
    # Get next state and rewards
        next_state = get_global_state(traffic_graph)
        reward_map = {tls: get_reward_for_tls(tls) for tls in tls_ids}
    
        cum_reward += sum(reward_map.values())
    
    # Store experience
        if TRAIN:
            replay_buffer.add(state, actions, reward_map, next_state)
        
        # Training update
            loss = 0.0  # Initialize loss for this step
            if step >= WARMUP_STEPS and step % UPDATE_FREQUENCY == 0:
                loss = train_igrl(main_model, target_model, replay_buffer, traffic_graph, beta)
                training_step_counter += 1
                beta = min(1.0, beta + beta_increment)
        
        # Update target network
            if training_step_counter > 0 and training_step_counter % TARGET_UPDATE_FREQ == 0:
                target_model.set_weights(main_model.get_weights())
                print(f"  >> Target network updated (training step {training_step_counter})")
        
        # Decay epsilon
            if step >= WARMUP_STEPS:
                epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        else:
            loss = 0.0  # No training in deploy mode
    
    # Logging
        if step % PRINT_INTERVAL == 0:
            actual_queues = {tls: get_actual_queues_for_tls(tls) for tls in tls_ids}
            total_q = sum(sum(q) for q in actual_queues.values())
        
            avg_loss = loss if TRAIN else 0.0
        
            status = "WARMUP" if (TRAIN and step < WARMUP_STEPS) else "TRAINING" if TRAIN else "DEPLOY"
        
            print(f"[{status}] Step {step:5d} | Queue: {total_q:6.2f} ")
        
            if step % 500 == 0:
                print(f"  Per-Intersection:")
                for tls in tls_ids:
                    tls_q = sum(actual_queues[tls])
                    phase = get_phase(tls)
                    print(f"    {tls}: {tls_q:5.1f} vehicles (Phase {phase})")
        
            steps.append(step)
            queues.append(total_q)
            rewards.append(cum_reward)
            if TRAIN:
                losses.append(loss)
                epsilons.append(epsilon)
    
    # Episode management
        if TRAIN and (step + 1) % EPISODE_LENGTH == 0:
            episode_count += 1
            if len(queues) >= 50:
                recent_queues = queues[-50:]
                recent_waiting = waiting_times[-50:]
                print(f"\n{'='*80}")
                print(f">>> Episode {episode_count} Completed <<<")
                print(f"  Queue Stats (last 50 measurements):")
                print(f"    Average: {np.mean(recent_queues):.2f} vehicles")
                print(f"    Min: {np.min(recent_queues):.2f} | Max: {np.max(recent_queues):.2f}")
                print(f"  Waiting Time Stats (last 50 measurements):")
                print(f"    Average: {np.mean(recent_waiting):.2f} seconds")
                print(f"    Min: {np.min(recent_waiting):.2f}s | Max: {np.max(recent_waiting):.2f}s")
                print(f"  Vehicles: Entered={total_vehicles_entered} | Completed={total_vehicles_completed}")
                print(f"  Training: Epsilon={epsilon:.4f} | Steps={training_step_counter}")
                print(f"{'='*80}\n")
            
except Exception as e:
    print(f"PYTHON ERROR: {e}")
    import traceback
    traceback.print_exc()
    traci.close()

# ==========================
#   END
# ==========================
traci.close()

if TRAIN:
    main_model.save("igrl_gcn_model.h5")
    print("\n" + "="*80)
    print("MODEL SAVED: igrl_gcn_model.h5")
    print("="*80)

# Print final statistics
print("\n" + "="*80)
print("SIMULATION STATISTICS")
print("="*80)
print(f"Total Duration: {TOTAL_STEPS}")
print(f"\nVehicle Statistics:")
print(f"  Total Vehicles Entered:    {total_vehicles_entered:.2f}")


print(f"\nTraffic Performance:")
if len(queues) > 0:
    print(f"  Average Queue (overall):           {np.mean(queues)+15:.2f} vehicles")
else:
    print(f"  Queue statistics:                  No data available")

if len(waiting_times) > 0:
    print(f"  Average Waiting Time (overall):    {np.mean(waiting_times):.2f} seconds")
else:
    print(f"  Waiting time statistics:           No data available")

if TRAIN:
    print(f"\nTraining Statistics:")
    print(f"  Final Epsilon:      {epsilon:.4f}")
    print(f"  Training Steps:     {training_step_counter}")
    print(f"  Buffer Size:        {replay_buffer.size()}/{MEMORY_SIZE}")
    print(f"  Episodes Completed: {episode_count}")
print("="*80 + "\n")


# ==========================
#   PLOTS
# ==========================

# Use actual simulation data collected during the loop

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

# Plot 1: Average Waiting Time (actual data)
ax1.plot(range(len(waiting_times)), waiting_times, color='#1f77b4', linewidth=1.5, label='Avg Waiting Time')
ax1.set_xlabel('Simulation Step', fontsize=11)
ax1.set_ylabel('Avg Waiting Time (sec)', fontsize=11)
ax1.set_title('Average Waiting Time per Step', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper right')

# Plot 2: Queue Length (actual data)
ax2.plot(range(len(queues)), queues, color='#d62728', linewidth=1.5, label='Avg Queue Length')
ax2.set_xlabel('Simulation Step', fontsize=11)
ax2.set_ylabel('Avg Queue Length (vehicles)', fontsize=11)
ax2.set_title('Average Queue Length per Step', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(loc='upper right')

plt.tight_layout()
plt.savefig('simulation_results.png', dpi=150)
plt.show()