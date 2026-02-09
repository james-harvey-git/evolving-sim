#!/usr/bin/env python3
"""
Evolving AIs Simulation - High Performance Python Implementation

This version uses NumPy for vectorized operations and Numba JIT compilation
for neural network inference, achieving reasonable performance with thousands
of entities while remaining easy to modify and extend.

Requirements:
    pip install numpy pygame numba

Usage:
    python simulation.py [--predators N] [--prey N] [--plants N] [--world-size N]
"""

import numpy as np
import pygame
from numba import jit
import argparse
import time
from dataclasses import dataclass

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class Config:
    # World
    world_width: int = 2000
    world_height: int = 2000
    viewport_width: int = 1200
    viewport_height: int = 900
    
    # Population
    initial_predators: int = 100
    initial_prey: int = 400
    initial_plants: int = 800
    max_entities: int = 20000
    
    # Energy
    base_energy_cost: float = 0.02
    speed_energy_cost: float = 0.12
    health_drain_rate: float = 0.5
    
    # Reproduction
    reproduction_threshold: float = 60.0
    reproduction_cost: float = 30.0
    prey_reproduction_chance: float = 0.5
    predator_reproduction_chance: float = 0.4
    
    # Combat
    prey_defense_base: float = 0.4
    prey_defense_per_ally: float = 0.2
    prey_counter_damage: float = 10.0
    prey_counter_damage_per_ally: float = 5.0
    
    # Food values
    prey_energy_value: float = 60.0
    plant_energy_value: float = 40.0
    food_energy_value: float = 40.0
    
    # Plants
    plant_growth_rate: float = 0.2
    plant_spread_chance: float = 0.02
    random_plant_spawn_chance: float = 0.1
    
    # Vision
    predator_vision_rays: int = 12
    prey_vision_rays: int = 20
    predator_vision_range: float = 80.0
    prey_vision_range: float = 100.0
    predator_vision_angle: float = np.pi
    prey_vision_angle: float = np.pi * 1.5
    
    # Neural Network
    nn_input_size: int = 25
    nn_output_size: int = 2
    mutation_rate: float = 0.1
    
    # Spatial grid
    grid_cell_size: int = 50


# Entity type constants
ENTITY_NONE = 0
ENTITY_PREDATOR = 1
ENTITY_PREY = 2
ENTITY_PLANT = 3
ENTITY_FOOD = 4


# ============================================================================
# NEURAL NETWORK - Numba JIT Optimized
# ============================================================================

@jit(nopython=True, cache=True)
def tanh_activation(x):
    return np.tanh(x)


@jit(nopython=True, cache=True)
def nn_forward(inputs, weights1, biases1, weights2, biases2):
    """Simple 2-layer neural network forward pass."""
    hidden = tanh_activation(inputs @ weights1 + biases1)
    output = tanh_activation(hidden @ weights2 + biases2)
    return output


class NeuralNetwork:
    """Simple feedforward neural network with mutation."""
    
    def __init__(self, input_size=25, hidden_size=16, output_size=2):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Xavier initialization
        self.weights1 = np.random.randn(input_size, hidden_size).astype(np.float32) * np.sqrt(2.0 / input_size)
        self.biases1 = np.zeros(hidden_size, dtype=np.float32)
        self.weights2 = np.random.randn(hidden_size, output_size).astype(np.float32) * np.sqrt(2.0 / hidden_size)
        self.biases2 = np.zeros(output_size, dtype=np.float32)
    
    def forward(self, inputs):
        return nn_forward(inputs, self.weights1, self.biases1, self.weights2, self.biases2)
    
    def mutate(self, rate=0.1):
        """Create a mutated copy of this network."""
        child = NeuralNetwork(self.input_size, self.hidden_size, self.output_size)
        
        child.weights1 = self.weights1.copy()
        child.biases1 = self.biases1.copy()
        child.weights2 = self.weights2.copy()
        child.biases2 = self.biases2.copy()
        
        # Mutate weights
        mask1 = np.random.random(child.weights1.shape) < rate
        child.weights1 += mask1 * np.random.randn(*child.weights1.shape).astype(np.float32) * 0.2
        
        mask2 = np.random.random(child.biases1.shape) < rate
        child.biases1 += mask2 * np.random.randn(*child.biases1.shape).astype(np.float32) * 0.2
        
        mask3 = np.random.random(child.weights2.shape) < rate
        child.weights2 += mask3 * np.random.randn(*child.weights2.shape).astype(np.float32) * 0.2
        
        mask4 = np.random.random(child.biases2.shape) < rate
        child.biases2 += mask4 * np.random.randn(*child.biases2.shape).astype(np.float32) * 0.2
        
        # Structural mutation: change hidden layer size (rare)
        if np.random.random() < rate * 0.1:
            new_hidden = max(4, min(32, child.hidden_size + np.random.choice([-2, -1, 1, 2])))
            if new_hidden != child.hidden_size:
                child.hidden_size = new_hidden
                child.weights1 = np.random.randn(child.input_size, new_hidden).astype(np.float32) * 0.25
                child.biases1 = np.zeros(new_hidden, dtype=np.float32)
                child.weights2 = np.random.randn(new_hidden, child.output_size).astype(np.float32) * 0.25
                child.biases2 = np.zeros(child.output_size, dtype=np.float32)
        
        return child


# ============================================================================
# SPATIAL GRID
# ============================================================================

class SpatialGrid:
    """Hash grid for efficient spatial queries."""
    
    def __init__(self, width, height, cell_size):
        self.cell_size = cell_size
        self.cols = (width + cell_size - 1) // cell_size
        self.rows = (height + cell_size - 1) // cell_size
        self.cells = [[] for _ in range(self.cols * self.rows)]
    
    def clear(self):
        for cell in self.cells:
            cell.clear()
    
    def get_cell_index(self, x, y):
        col = max(0, min(self.cols - 1, int(x) // self.cell_size))
        row = max(0, min(self.rows - 1, int(y) // self.cell_size))
        return row * self.cols + col
    
    def insert(self, entity_id, x, y):
        idx = self.get_cell_index(x, y)
        self.cells[idx].append(entity_id)
    
    def get_nearby(self, x, y, radius=1):
        col = int(x) // self.cell_size
        row = int(y) // self.cell_size
        
        nearby = []
        for r in range(row - radius, row + radius + 1):
            for c in range(col - radius, col + radius + 1):
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    idx = r * self.cols + c
                    nearby.extend(self.cells[idx])
        
        return nearby


# ============================================================================
# SIMULATION
# ============================================================================

class Simulation:
    """Main simulation class with Structure of Arrays (SoA) entity storage."""
    
    def __init__(self, config: Config):
        self.config = config
        self.max_entities = config.max_entities
        
        # Entity data (Structure of Arrays)
        self.x = np.zeros(self.max_entities, dtype=np.float32)
        self.y = np.zeros(self.max_entities, dtype=np.float32)
        self.vx = np.zeros(self.max_entities, dtype=np.float32)
        self.vy = np.zeros(self.max_entities, dtype=np.float32)
        self.angle = np.zeros(self.max_entities, dtype=np.float32)
        self.energy = np.zeros(self.max_entities, dtype=np.float32)
        self.health = np.zeros(self.max_entities, dtype=np.float32)
        self.age = np.zeros(self.max_entities, dtype=np.int32)
        self.entity_type = np.zeros(self.max_entities, dtype=np.int8)
        self.alive = np.zeros(self.max_entities, dtype=np.bool_)
        self.growth_stage = np.zeros(self.max_entities, dtype=np.float32)
        self.size = np.zeros(self.max_entities, dtype=np.float32)
        self.max_speed = np.zeros(self.max_entities, dtype=np.float32)
        self.vision_range = np.zeros(self.max_entities, dtype=np.float32)
        self.vision_angle = np.zeros(self.max_entities, dtype=np.float32)
        self.vision_rays = np.zeros(self.max_entities, dtype=np.int32)
        
        self.brains = [None] * self.max_entities
        
        self.entity_count = 0
        self.sim_time = 0
        self.extinctions = 0
        
        self.grid = SpatialGrid(config.world_width, config.world_height, config.grid_cell_size)
        
        self.predator_count = 0
        self.prey_count = 0
        self.plant_count = 0
        self.food_count = 0
        
        self.pending_spawns = []
        self.pending_deaths = []
    
    def add_entity(self, entity_type, x, y, brain=None):
        if self.entity_count >= self.max_entities:
            return -1
        
        idx = self.entity_count
        self.entity_count += 1
        
        self.x[idx] = x
        self.y[idx] = y
        self.vx[idx] = 0
        self.vy[idx] = 0
        self.angle[idx] = np.random.random() * 2 * np.pi
        self.energy[idx] = 100.0
        self.health[idx] = 100.0
        self.age[idx] = 0
        self.entity_type[idx] = entity_type
        self.alive[idx] = True
        self.growth_stage[idx] = 0
        
        if entity_type == ENTITY_PREDATOR:
            self.size[idx] = 8.0
            self.max_speed[idx] = 2.0
            self.vision_range[idx] = self.config.predator_vision_range
            self.vision_angle[idx] = self.config.predator_vision_angle
            self.vision_rays[idx] = self.config.predator_vision_rays
            self.brains[idx] = brain if brain else NeuralNetwork()
        elif entity_type == ENTITY_PREY:
            self.size[idx] = 6.0
            self.max_speed[idx] = 2.5
            self.vision_range[idx] = self.config.prey_vision_range
            self.vision_angle[idx] = self.config.prey_vision_angle
            self.vision_rays[idx] = self.config.prey_vision_rays
            self.brains[idx] = brain if brain else NeuralNetwork()
        elif entity_type == ENTITY_PLANT:
            self.size[idx] = 3.0
            self.max_speed[idx] = 0
        elif entity_type == ENTITY_FOOD:
            self.size[idx] = 4.0
            self.max_speed[idx] = 0
            self.energy[idx] = self.config.food_energy_value
        
        return idx
    
    def init(self):
        self.entity_count = 0
        self.sim_time = 0
        self.alive[:] = False
        
        for _ in range(self.config.initial_plants):
            x = np.random.random() * self.config.world_width
            y = np.random.random() * self.config.world_height
            self.add_entity(ENTITY_PLANT, x, y)
        
        for _ in range(self.config.initial_prey):
            x = np.random.random() * self.config.world_width
            y = np.random.random() * self.config.world_height
            self.add_entity(ENTITY_PREY, x, y)
        
        for _ in range(self.config.initial_predators):
            x = np.random.random() * self.config.world_width
            y = np.random.random() * self.config.world_height
            self.add_entity(ENTITY_PREDATOR, x, y)
        
        self.update_stats()
    
    def get_vision_input(self, idx, nearby):
        zones = 5
        inputs = np.zeros(self.config.nn_input_size, dtype=np.float32)
        
        ex, ey = self.x[idx], self.y[idx]
        e_angle = self.angle[idx]
        rays = self.vision_rays[idx]
        v_range = self.vision_range[idx]
        v_angle = self.vision_angle[idx]
        
        rays_per_zone = rays // zones
        angle_start = e_angle - v_angle / 2
        angle_increment = v_angle / max(1, rays)
        range_sq = v_range * v_range
        
        input_idx = 0
        for zone in range(zones):
            closest_dist = float('inf')
            closest_type = 0
            
            zone_start = zone * rays_per_zone
            zone_end = zone_start + rays_per_zone
            
            for ray_idx in range(zone_start, zone_end):
                ray_angle = angle_start + ray_idx * angle_increment
                dx = np.cos(ray_angle)
                dy = np.sin(ray_angle)
                
                for other_id in nearby:
                    if other_id == idx or not self.alive[other_id]:
                        continue
                    
                    ox = self.x[other_id] - ex
                    oy = self.y[other_id] - ey
                    dist_sq = ox * ox + oy * oy
                    
                    if dist_sq > range_sq or dist_sq < 0.001:
                        continue
                    
                    dist = np.sqrt(dist_sq)
                    dot = (ox * dx + oy * dy) / dist
                    
                    if dot < 0.95:
                        continue
                    
                    if dist < closest_dist:
                        closest_dist = dist
                        closest_type = self.entity_type[other_id]
            
            inputs[input_idx] = (1.0 - closest_dist / v_range) if closest_dist < float('inf') else 0.0
            inputs[input_idx + 1] = closest_type / 4.0
            input_idx += 2
        
        inputs[input_idx] = self.energy[idx] / 100.0
        inputs[input_idx + 1] = self.health[idx] / 100.0
        inputs[input_idx + 2] = np.cos(e_angle)
        inputs[input_idx + 3] = np.sin(e_angle)
        
        ms = self.max_speed[idx]
        inputs[input_idx + 4] = self.vx[idx] / ms if ms > 0 else 0
        inputs[input_idx + 5] = self.vy[idx] / ms if ms > 0 else 0
        
        return inputs
    
    def update_creature(self, idx):
        if not self.alive[idx]:
            return
        
        entity_type = self.entity_type[idx]
        if entity_type not in (ENTITY_PREDATOR, ENTITY_PREY):
            return
        
        self.age[idx] += 1
        
        nearby = self.grid.get_nearby(self.x[idx], self.y[idx], 3)
        inputs = self.get_vision_input(idx, nearby)
        outputs = self.brains[idx].forward(inputs)
        
        target_angle = self.angle[idx] + outputs[0] * 0.3
        target_speed = abs(outputs[1]) * self.max_speed[idx]
        
        self.angle[idx] = target_angle
        self.vx[idx] = np.cos(target_angle) * target_speed
        self.vy[idx] = np.sin(target_angle) * target_speed
        
        self.x[idx] += self.vx[idx]
        self.y[idx] += self.vy[idx]
        
        self.x[idx] = np.clip(self.x[idx], 0, self.config.world_width)
        self.y[idx] = np.clip(self.y[idx], 0, self.config.world_height)
        
        speed_factor = target_speed / self.max_speed[idx]
        self.energy[idx] -= self.config.base_energy_cost + speed_factor ** 2 * self.config.speed_energy_cost
        
        if self.energy[idx] <= 0:
            self.energy[idx] = 0
            self.health[idx] -= self.config.health_drain_rate
        
        if self.health[idx] <= 0:
            self.pending_deaths.append(idx)
            self.pending_spawns.append((ENTITY_FOOD, self.x[idx], self.y[idx], None))
    
    def update_plant(self, idx):
        if not self.alive[idx] or self.entity_type[idx] != ENTITY_PLANT:
            return
        
        self.growth_stage[idx] = min(100.0, self.growth_stage[idx] + self.config.plant_growth_rate)
        self.size[idx] = 3.0 + (self.growth_stage[idx] / 100.0) * 5.0
        
        if self.growth_stage[idx] >= 100.0 and np.random.random() < self.config.plant_spread_chance:
            angle = np.random.random() * 2 * np.pi
            dist = 20.0 + np.random.random() * 30.0
            nx = np.clip(self.x[idx] + np.cos(angle) * dist, 0, self.config.world_width)
            ny = np.clip(self.y[idx] + np.sin(angle) * dist, 0, self.config.world_height)
            self.pending_spawns.append((ENTITY_PLANT, nx, ny, None))
    
    def handle_collisions(self):
        for i in range(self.entity_count):
            if not self.alive[i]:
                continue
            
            t1 = self.entity_type[i]
            if t1 == ENTITY_PLANT:
                continue
            
            nearby = self.grid.get_nearby(self.x[i], self.y[i], 1)
            
            for j in nearby:
                if j <= i or not self.alive[j]:
                    continue
                
                dx = self.x[i] - self.x[j]
                dy = self.y[i] - self.y[j]
                dist_sq = dx * dx + dy * dy
                min_dist = self.size[i] + self.size[j]
                
                if dist_sq >= min_dist * min_dist:
                    continue
                
                t2 = self.entity_type[j]
                
                # Predator vs Prey
                if (t1 == ENTITY_PREDATOR and t2 == ENTITY_PREY) or \
                   (t1 == ENTITY_PREY and t2 == ENTITY_PREDATOR):
                    
                    pred_id = i if t1 == ENTITY_PREDATOR else j
                    prey_id = j if t1 == ENTITY_PREDATOR else i
                    
                    nearby_allies = 0
                    for k in nearby:
                        if k != prey_id and self.alive[k] and self.entity_type[k] == ENTITY_PREY:
                            adx = self.x[k] - self.x[prey_id]
                            ady = self.y[k] - self.y[prey_id]
                            if adx * adx + ady * ady < 2500:
                                nearby_allies += 1
                    
                    escape_chance = self.config.prey_defense_base + nearby_allies * self.config.prey_defense_per_ally
                    
                    if np.random.random() < escape_chance:
                        self.health[pred_id] -= self.config.prey_counter_damage + nearby_allies * self.config.prey_counter_damage_per_ally
                        self.energy[prey_id] -= 5.0
                        
                        if self.health[pred_id] <= 0:
                            self.pending_deaths.append(pred_id)
                            self.pending_spawns.append((ENTITY_FOOD, self.x[pred_id], self.y[pred_id], None))
                    else:
                        self.energy[pred_id] = min(100.0, self.energy[pred_id] + self.config.prey_energy_value)
                        self.pending_deaths.append(prey_id)
                        self.pending_spawns.append((ENTITY_FOOD, self.x[prey_id], self.y[prey_id], None))
                        
                        if self.energy[pred_id] > self.config.reproduction_threshold and \
                           np.random.random() < self.config.predator_reproduction_chance:
                            self.energy[pred_id] -= self.config.reproduction_cost
                            ox = np.random.uniform(-10, 10)
                            oy = np.random.uniform(-10, 10)
                            child_brain = self.brains[pred_id].mutate(self.config.mutation_rate)
                            self.pending_spawns.append((ENTITY_PREDATOR, self.x[pred_id] + ox, self.y[pred_id] + oy, child_brain))
                
                # Prey vs Plant
                elif (t1 == ENTITY_PREY and t2 == ENTITY_PLANT) or \
                     (t1 == ENTITY_PLANT and t2 == ENTITY_PREY):
                    
                    prey_id = i if t1 == ENTITY_PREY else j
                    plant_id = j if t1 == ENTITY_PREY else i
                    
                    self.energy[prey_id] = min(100.0, self.energy[prey_id] + self.config.plant_energy_value)
                    self.pending_deaths.append(plant_id)
                    
                    if self.energy[prey_id] > self.config.reproduction_threshold and \
                       np.random.random() < self.config.prey_reproduction_chance:
                        self.energy[prey_id] -= self.config.reproduction_cost
                        ox = np.random.uniform(-10, 10)
                        oy = np.random.uniform(-10, 10)
                        child_brain = self.brains[prey_id].mutate(self.config.mutation_rate)
                        self.pending_spawns.append((ENTITY_PREY, self.x[prey_id] + ox, self.y[prey_id] + oy, child_brain))
                
                # Predator vs Food
                elif (t1 == ENTITY_PREDATOR and t2 == ENTITY_FOOD) or \
                     (t1 == ENTITY_FOOD and t2 == ENTITY_PREDATOR):
                    
                    pred_id = i if t1 == ENTITY_PREDATOR else j
                    food_id = j if t1 == ENTITY_PREDATOR else i
                    
                    self.energy[pred_id] = min(100.0, self.energy[pred_id] + self.config.food_energy_value)
                    self.pending_deaths.append(food_id)
    
    def update(self):
        self.sim_time += 1
        self.pending_spawns.clear()
        self.pending_deaths.clear()
        
        self.grid.clear()
        for i in range(self.entity_count):
            if self.alive[i]:
                self.grid.insert(i, self.x[i], self.y[i])
        
        for i in range(self.entity_count):
            self.update_creature(i)
        
        for i in range(self.entity_count):
            self.update_plant(i)
        
        self.handle_collisions()
        
        if np.random.random() < self.config.random_plant_spawn_chance:
            x = np.random.random() * self.config.world_width
            y = np.random.random() * self.config.world_height
            self.pending_spawns.append((ENTITY_PLANT, x, y, None))
        
        for idx in set(self.pending_deaths):
            self.alive[idx] = False
        
        for entity_type, x, y, brain in self.pending_spawns:
            self.add_entity(entity_type, x, y, brain)
        
        if self.sim_time % 100 == 0:
            self.compact()
        
        self.update_stats()
        
        if self.predator_count == 0 or self.prey_count == 0:
            self.extinctions += 1
            print(f"\nExtinction at time {self.sim_time}: Predators={self.predator_count}, Prey={self.prey_count}")
            self.init()
    
    def compact(self):
        alive_mask = self.alive[:self.entity_count]
        alive_indices = np.where(alive_mask)[0]
        new_count = len(alive_indices)
        
        if new_count == self.entity_count:
            return
        
        self.x[:new_count] = self.x[alive_indices]
        self.y[:new_count] = self.y[alive_indices]
        self.vx[:new_count] = self.vx[alive_indices]
        self.vy[:new_count] = self.vy[alive_indices]
        self.angle[:new_count] = self.angle[alive_indices]
        self.energy[:new_count] = self.energy[alive_indices]
        self.health[:new_count] = self.health[alive_indices]
        self.age[:new_count] = self.age[alive_indices]
        self.entity_type[:new_count] = self.entity_type[alive_indices]
        self.alive[:new_count] = True
        self.alive[new_count:self.entity_count] = False
        self.growth_stage[:new_count] = self.growth_stage[alive_indices]
        self.size[:new_count] = self.size[alive_indices]
        self.max_speed[:new_count] = self.max_speed[alive_indices]
        self.vision_range[:new_count] = self.vision_range[alive_indices]
        self.vision_angle[:new_count] = self.vision_angle[alive_indices]
        self.vision_rays[:new_count] = self.vision_rays[alive_indices]
        
        new_brains = [self.brains[i] for i in alive_indices]
        for i, brain in enumerate(new_brains):
            self.brains[i] = brain
        
        self.entity_count = new_count
    
    def update_stats(self):
        alive_types = self.entity_type[:self.entity_count][self.alive[:self.entity_count]]
        self.predator_count = int(np.sum(alive_types == ENTITY_PREDATOR))
        self.prey_count = int(np.sum(alive_types == ENTITY_PREY))
        self.plant_count = int(np.sum(alive_types == ENTITY_PLANT))
        self.food_count = int(np.sum(alive_types == ENTITY_FOOD))


# ============================================================================
# RENDERER
# ============================================================================

class Renderer:
    """Pygame-based renderer with camera controls."""
    
    def __init__(self, config: Config):
        self.config = config
        pygame.init()
        pygame.font.init()
        
        self.screen = pygame.display.set_mode(
            (config.viewport_width, config.viewport_height),
            pygame.RESIZABLE
        )
        pygame.display.set_caption("Evolving AIs Simulation - High Performance Python")
        
        self.font = pygame.font.SysFont('monospace', 14)
        self.small_font = pygame.font.SysFont('monospace', 12)
        
        self.camera_x = 0
        self.camera_y = 0
        self.zoom = 0.5
        
        self.bg_color = (10, 14, 26)
        self.grid_color = (26, 31, 46)
        self.predator_color = (239, 68, 68)
        self.prey_color = (59, 130, 246)
        self.plant_color = (34, 197, 94)
        self.food_color = (168, 85, 247)
        self.text_color = (255, 255, 255)
    
    def world_to_screen(self, wx, wy):
        sx = int((wx - self.camera_x) * self.zoom)
        sy = int((wy - self.camera_y) * self.zoom)
        return sx, sy
    
    def render(self, sim: Simulation):
        self.screen.fill(self.bg_color)
        
        # Draw grid
        for x in range(0, self.config.world_width, 100):
            sx1, sy1 = self.world_to_screen(x, 0)
            sx2, sy2 = self.world_to_screen(x, self.config.world_height)
            pygame.draw.line(self.screen, self.grid_color, (sx1, sy1), (sx2, sy2))
        
        for y in range(0, self.config.world_height, 100):
            sx1, sy1 = self.world_to_screen(0, y)
            sx2, sy2 = self.world_to_screen(self.config.world_width, y)
            pygame.draw.line(self.screen, self.grid_color, (sx1, sy1), (sx2, sy2))
        
        vw, vh = self.config.viewport_width, self.config.viewport_height
        
        for i in range(sim.entity_count):
            if not sim.alive[i]:
                continue
            
            sx, sy = self.world_to_screen(sim.x[i], sim.y[i])
            size = max(1, int(sim.size[i] * self.zoom))
            
            if sx < -size or sx > vw + size or sy < -size or sy > vh + size:
                continue
            
            entity_type = sim.entity_type[i]
            
            if entity_type == ENTITY_PLANT:
                pygame.draw.circle(self.screen, self.plant_color, (sx, sy), size)
            
            elif entity_type == ENTITY_FOOD:
                pygame.draw.circle(self.screen, self.food_color, (sx, sy), size)
            
            elif entity_type == ENTITY_PREY:
                pygame.draw.circle(self.screen, self.prey_color, (sx, sy), size)
            
            elif entity_type == ENTITY_PREDATOR:
                angle = sim.angle[i]
                cos_a, sin_a = np.cos(angle), np.sin(angle)
                
                x1 = sx + int(size * cos_a)
                y1 = sy + int(size * sin_a)
                
                back_angle1 = angle + 2.356
                back_angle2 = angle - 2.356
                
                x2 = sx + int(size * np.cos(back_angle1))
                y2 = sy + int(size * np.sin(back_angle1))
                
                x3 = sx + int(size * np.cos(back_angle2))
                y3 = sy + int(size * np.sin(back_angle2))
                
                pygame.draw.polygon(self.screen, self.predator_color, [(x1, y1), (x2, y2), (x3, y3)])
        
        self.draw_hud(sim)
        pygame.display.flip()
    
    def draw_hud(self, sim: Simulation):
        total = sim.predator_count + sim.prey_count + sim.plant_count + sim.food_count
        
        lines = [
            f"Time: {sim.sim_time} | Pred: {sim.predator_count} | Prey: {sim.prey_count} | Plants: {sim.plant_count} | Food: {sim.food_count} | Total: {total}",
            f"Extinctions: {sim.extinctions} | Zoom: {self.zoom:.2f}",
        ]
        
        y = 10
        for line in lines:
            text = self.font.render(line, True, self.text_color)
            self.screen.blit(text, (10, y))
            y += 20
        
        controls = "WASD: Pan | Scroll: Zoom | Space: Pause | R: Reset | ESC: Quit"
        text = self.small_font.render(controls, True, self.text_color)
        self.screen.blit(text, (10, self.config.viewport_height - 25))
    
    def handle_events(self, sim: Simulation):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False, False
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False, False
                elif event.key == pygame.K_SPACE:
                    return True, True
                elif event.key == pygame.K_r:
                    sim.extinctions = 0
                    sim.init()
            
            elif event.type == pygame.MOUSEWHEEL:
                if event.y > 0:
                    self.zoom *= 1.1
                else:
                    self.zoom *= 0.9
                self.zoom = max(0.1, min(5.0, self.zoom))
            
            elif event.type == pygame.VIDEORESIZE:
                self.config.viewport_width = event.w
                self.config.viewport_height = event.h
                self.screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)
        
        keys = pygame.key.get_pressed()
        speed = 20 / self.zoom
        if keys[pygame.K_w]:
            self.camera_y -= speed
        if keys[pygame.K_s]:
            self.camera_y += speed
        if keys[pygame.K_a]:
            self.camera_x -= speed
        if keys[pygame.K_d]:
            self.camera_x += speed
        
        return True, False
    
    def cleanup(self):
        pygame.quit()


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Evolving AIs Simulation')
    parser.add_argument('--predators', type=int, default=100, help='Initial predator count')
    parser.add_argument('--prey', type=int, default=400, help='Initial prey count')
    parser.add_argument('--plants', type=int, default=800, help='Initial plant count')
    parser.add_argument('--world-size', type=int, default=2000, help='World width and height')
    parser.add_argument('--max-entities', type=int, default=20000, help='Maximum entities')
    args = parser.parse_args()
    
    config = Config()
    config.initial_predators = args.predators
    config.initial_prey = args.prey
    config.initial_plants = args.plants
    config.world_width = args.world_size
    config.world_height = args.world_size
    config.max_entities = args.max_entities
    
    print("=== Evolving AIs Simulation (Python) ===")
    print(f"World Size: {config.world_width}x{config.world_height}")
    print(f"Initial: {config.initial_predators} predators, {config.initial_prey} prey, {config.initial_plants} plants")
    print(f"Max Entities: {config.max_entities}")
    
    sim = Simulation(config)
    sim.init()
    
    renderer = Renderer(config)
    
    running = True
    paused = False
    clock = pygame.time.Clock()
    
    last_time = time.time()
    frame_count = 0
    
    while running:
        cont, toggle_pause = renderer.handle_events(sim)
        if not cont:
            break
        if toggle_pause:
            paused = not paused
        
        if not paused:
            sim.update()
        
        renderer.render(sim)
        
        clock.tick(60)
        frame_count += 1
        
        current_time = time.time()
        if current_time - last_time >= 1.0:
            fps = frame_count / (current_time - last_time)
            total = sim.predator_count + sim.prey_count + sim.plant_count + sim.food_count
            print(f"\rFPS: {fps:.1f} | Entities: {total} | Time: {sim.sim_time}", end="", flush=True)
            frame_count = 0
            last_time = current_time
    
    print()
    renderer.cleanup()


if __name__ == "__main__":
    main()
