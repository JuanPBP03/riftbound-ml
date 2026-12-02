"""All the games training plays at once, behind one interface.

    games = make_games(cfg)
    observation = games.reset()                       # dict of arrays, (num_envs, ...)
    observation, rewards, dones, continues, finished = games.step(actions)
    games.set_opponents(spec, snapshot_paths)          # from the next game on (curriculum.py)
    seats, both_seats = games.seats()                  # whose decision each observation is (self-play)
    games.engine_errors(); games.close()

Two ways to run them (config.num_workers):

  * In this process (num_workers = 0): the games are stepped one after another,
    or on a thread pool (num_threads). Threads only help when the engine does
    the work (ISMCTS opponents): building observations is Python, and Python
    runs on one core at a time.

  * In worker processes (num_workers > 0): each worker runs a share of the
    games completely – the engine, the opponent, building observations,
    splitting choices – in its own Python, so they really run in parallel.
    Observations come back through shared memory (no copying through pipes);
    only the actions, rewards and game summaries travel as messages.

Both give exactly the same games for the same seeds.
"""
import atexit
import dataclasses
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory

import numpy as np
import torch

from rbml.env import RiftboundEnv, step_games


def make_games(cfg):
    return WorkerGames(cfg) if cfg.num_workers > 0 else InProcessGames(cfg)


def env_seed(cfg, env_index):
    """Each game environment's seed. Different runs never share one: --seed,
    the resume count (game_seed_offset) and the environment each get their own
    digits, as long as num_envs < 10,000 and a run is resumed < 100 times.
    (Before, it was seed*100 + env_index: with more than 100 environments,
    --seed 1 and --seed 2 played many of the same games.)"""
    if not (0 <= env_index < 10_000 and 0 <= cfg.game_seed_offset < 100):
        raise ValueError("env_seed: needs num_envs < 10,000 and fewer than 100 resumes")
    return (cfg.seed * 100 + cfg.game_seed_offset) * 10_000 + env_index


def stack(observations):
    """List of observation dicts (one per game) → one dict of arrays."""
    return {part: np.stack([observation[part] for observation in observations]) for part in observations[0]}


# ─── In this process ──────────────────────────────────────────────────────────

class InProcessGames:
    def __init__(self, cfg):
        self.envs = [RiftboundEnv(cfg, seed=env_seed(cfg, index)) for index in range(cfg.num_envs)]
        self.pool = ThreadPoolExecutor(cfg.num_threads) if cfg.num_threads > 1 else None

    def reset(self):
        return stack([env.reset() for env in self.envs])

    def step(self, actions):
        observations, rewards, dones, continues, finished = step_games(self.envs, actions, self.pool)
        return (stack(observations), np.asarray(rewards, dtype=np.float32), np.asarray(dones),
                np.asarray(continues), finished)

    def set_opponents(self, opponent_spec, snapshot_paths=()):
        for env in self.envs:
            env.set_opponents(opponent_spec, snapshot_paths)

    def seats(self):
        """For the current observations: the seat making each decision, and
        whether its game is a "self" game (the learner plays both seats)."""
        return (np.array([env.acting_seat for env in self.envs]),
                np.array([env.both_seats for env in self.envs]))

    def engine_errors(self):
        return sum(env.engine_errors for env in self.envs)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


# ─── In worker processes ──────────────────────────────────────────────────────

class SharedObservations:
    """One shared-memory array per observation part, shape (num_envs, ...)."""

    def __init__(self, layout, create, names=None):
        self.layout = layout                       # part → (shape, dtype string)
        self.memory, self.arrays = {}, {}
        for part, (shape, dtype) in layout.items():
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            if create:
                memory = shared_memory.SharedMemory(create=True, size=max(size, 1))
            else:
                memory = shared_memory.SharedMemory(name=names[part])
            self.memory[part] = memory
            self.arrays[part] = np.ndarray(shape, dtype=dtype, buffer=memory.buf)

    def names(self):
        return {part: memory.name for part, memory in self.memory.items()}

    def write(self, env_index, observation):
        for part, array in self.arrays.items():
            array[env_index] = observation[part]

    def copy(self):
        """A private copy (the workers overwrite the shared arrays every step)."""
        return {part: array.copy() for part, array in self.arrays.items()}

    def close(self, unlink=False):
        self.arrays.clear()
        for memory in self.memory.values():
            memory.close()
            if unlink:
                memory.unlink()


def worker_main(cfg, env_indices, layout, names, connection):
    """Runs in a worker process: owns the games env_indices, answers commands."""
    shared = None
    torch.set_num_threads(1)                       # snapshot opponents: one core per worker
    try:
        shared = SharedObservations(layout, create=False, names=names)
        envs = [RiftboundEnv(cfg, seed=env_seed(cfg, index)) for index in env_indices]
        while True:
            command, payload = connection.recv()
            if command == "reset":
                for env_index, env in zip(env_indices, envs):
                    shared.write(env_index, env.reset())
                connection.send(("ok", [(env.acting_seat, env.both_seats) for env in envs]))
            elif command == "step":
                rewards, dones, continues, finished = [], [], [], []
                for env_index, env, action in zip(env_indices, envs, payload):
                    observation, reward, done = env.step(action)
                    continues.append(env.last_step_continues_choice)
                    if done:
                        finished.append(env.last_game)
                        observation = env.reset()
                    shared.write(env_index, observation)
                    rewards.append(reward)
                    dones.append(done)
                errors = sum(env.engine_errors for env in envs)
                seats = [(env.acting_seat, env.both_seats) for env in envs]
                connection.send(("ok", (rewards, dones, continues, finished, errors, seats)))
            elif command == "opponents":
                for env in envs:
                    env.set_opponents(*payload)
                connection.send(("ok", None))
            elif command == "close":
                break
    except Exception as error:                     # report it to the trainer instead of hanging it
        import traceback
        connection.send(("error", f"{error}\n{traceback.format_exc()}"))
    finally:
        if shared is not None:
            shared.close()
        connection.close()


class WorkerGames:
    def __init__(self, cfg):
        num_workers = min(cfg.num_workers, cfg.num_envs)
        # The observation layout, from one throwaway game in this process
        # (against a built-in opponent: there may be no snapshots yet).
        example = RiftboundEnv(dataclasses.replace(cfg, opponent="random"), seed=env_seed(cfg, 0)).reset()
        layout = {part: ((cfg.num_envs,) + array.shape, array.dtype.str) for part, array in example.items()}
        self.shared = SharedObservations(layout, create=True)

        context = mp.get_context("spawn")          # a fresh Python per worker (safe with CUDA)
        self.connections, self.processes, self.slices = [], [], []
        for worker in range(num_workers):
            env_indices = list(range(worker, cfg.num_envs, num_workers))
            parent_end, child_end = context.Pipe()
            process = context.Process(target=worker_main, daemon=True,
                                      args=(cfg, env_indices, layout, self.shared.names(), child_end))
            process.start()
            child_end.close()
            self.connections.append(parent_end)
            self.processes.append(process)
            self.slices.append(env_indices)
        self.num_envs = cfg.num_envs
        self.errors_per_worker = [0] * num_workers
        self.acting_seats = np.zeros(cfg.num_envs, dtype=np.int64)
        self.both_seats = np.zeros(cfg.num_envs, dtype=bool)
        atexit.register(self.close)        # also on Ctrl+C: stop the workers, free the shared memory

    def _ask_all(self, command, payloads):
        for connection, payload in zip(self.connections, payloads):
            connection.send((command, payload))
        answers = []
        for worker, connection in enumerate(self.connections):
            status, answer = connection.recv()
            if status == "error":
                self.close()
                raise RuntimeError(f"game worker {worker} failed:\n{answer}")
            answers.append(answer)
        return answers

    def reset(self):
        answers = self._ask_all("reset", [None] * len(self.connections))
        for indices, worker_seats in zip(self.slices, answers):
            self._store_seats(indices, worker_seats)
        return self.shared.copy()

    def _store_seats(self, indices, worker_seats):
        self.acting_seats[indices] = [seat for seat, _ in worker_seats]
        self.both_seats[indices] = [both for _, both in worker_seats]

    def seats(self):
        """See InProcessGames.seats."""
        return self.acting_seats.copy(), self.both_seats.copy()

    def step(self, actions):
        answers = self._ask_all("step", [[actions[i] for i in indices] for indices in self.slices])
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        continues = np.zeros(self.num_envs, dtype=bool)
        finished = []
        for worker, (indices, (worker_rewards, worker_dones, worker_continues, worker_finished,
                               errors, worker_seats)) in enumerate(zip(self.slices, answers)):
            self._store_seats(indices, worker_seats)
            rewards[indices] = worker_rewards
            dones[indices] = worker_dones
            continues[indices] = worker_continues
            finished += worker_finished
            self.errors_per_worker[worker] = errors
        return self.shared.copy(), rewards, dones, continues, finished

    def set_opponents(self, opponent_spec, snapshot_paths=()):
        self._ask_all("opponents", [(opponent_spec, list(snapshot_paths))] * len(self.connections))

    def engine_errors(self):
        return sum(self.errors_per_worker)

    def close(self):
        for connection in self.connections:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
        self.connections, self.processes = [], []
        if self.shared is not None:
            self.shared.close(unlink=True)
            self.shared = None
