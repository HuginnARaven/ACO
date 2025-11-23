import numpy as np
import random

class RankBasedACO:
    def __init__(self, demand, capacity, coords=None, dist_matrix=None, n_ants=20, alpha=1.0, beta=2.0, rho=0.1, q=100, w_rank=6):

        if dist_matrix is not None:
            self.dist_matrix = np.array(dist_matrix)
            self.n_nodes = len(dist_matrix)
            self.coords = None
        else:
            self.coords = coords
            self.n_nodes = len(coords)
            self.dist_matrix = self._calculate_dist_matrix()
        
        self.demand = demand
        self.capacity = capacity
        self.n_ants = n_ants
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = q
        self.w_rank = w_rank

        self.tau = np.ones((self.n_nodes, self.n_nodes)) * 0.1
        self.global_best_tour = None
        self.global_best_dist = float('inf')

    def _calculate_dist_matrix(self):
        n = len(self.coords)
        dist = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                dist[i][j] = np.sqrt((self.coords[i][0]-self.coords[j][0])**2 + 
                                     (self.coords[i][1]-self.coords[j][1])**2)
        return dist

    def heuristic(self, i, j):
        d = self.dist_matrix[i][j]
        return 1.0 / d if d > 1e-4 else 10.0

    def run_epoch(self):
        all_tours = []
        all_dists = []
        
        for k in range(self.n_ants):
            tour, dist = self.build_tour()
            all_tours.append(tour)
            all_dists.append(dist)
            
            if dist < self.global_best_dist:
                self.global_best_dist = dist
                self.global_best_tour = tour
        
        self.update_pheromones_rank_based(all_tours, all_dists)
        
        return self.global_best_tour, self.global_best_dist

    def update_pheromones_rank_based(self, all_tours, all_dists):
            self.tau *= (1 - self.rho)
            ranked_ants = sorted(zip(all_tours, all_dists), key=lambda x: x[1])
            iteration_elite_count = self.w_rank - 1
            
            for r in range(iteration_elite_count):
                if r >= len(ranked_ants): break
                tour, dist = ranked_ants[r]
                rank = r + 1
                weight = self.w_rank - rank
                deposit = (self.Q / dist) * weight
                for i in range(len(tour) - 1):
                    u, v = tour[i], tour[i+1]
                    self.tau[u][v] += deposit
                    self.tau[v][u] += deposit 

            if self.global_best_tour:
                weight_bs = self.w_rank
                deposit_bs = (self.Q / self.global_best_dist) * weight_bs
                for i in range(len(self.global_best_tour) - 1):
                    u, v = self.global_best_tour[i], self.global_best_tour[i+1]
                    self.tau[u][v] += deposit_bs
                    self.tau[v][u] += deposit_bs

    def build_tour(self):
        unvisited = set(range(1, self.n_nodes))
        curr_node = 0
        curr_load = 0
        tour = [0]
        tour_dist = 0.0
        
        while unvisited:
            feasible = [n for n in unvisited if curr_load + self.demand[n] <= self.capacity]
            
            if not feasible:
                tour_dist += self.dist_matrix[curr_node][0]
                tour.append(0)
                curr_node = 0
                curr_load = 0
                continue
            
            next_node = self.select_next_node(curr_node, feasible)
            
            tour_dist += self.dist_matrix[curr_node][next_node]
            tour.append(next_node)
            curr_load += self.demand[next_node]
            curr_node = next_node
            unvisited.remove(next_node)
            
        if curr_node != 0:
            tour_dist += self.dist_matrix[curr_node][0]
            tour.append(0)
            
        return tour, tour_dist

    def select_next_node(self, curr_node, feasible_nodes):
        numerators = []
        denom = 0.0
        
        for n in feasible_nodes:
            tau_val = self.tau[curr_node][n]
            eta_val = self.heuristic(curr_node, n)
            val = (tau_val ** self.alpha) * (eta_val ** self.beta)
            numerators.append(val)
            denom += val
            
        if denom == 0:
            return random.choice(feasible_nodes)
            
        probs = [val / denom for val in numerators]
        return random.choices(feasible_nodes, weights=probs, k=1)[0]
