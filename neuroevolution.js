/**
 * Neuroevolution (Genetic Algorithm + Feedforward Neural Network)
 * for "Don't Trust The Floor".
 */

class NeuralNetwork {
  constructor(inputSize, hiddenSize, outputSize) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.outputSize = outputSize;

    // Weights: input -> hidden, hidden -> output
    this.w1 = NeuralNetwork.randomMatrix(hiddenSize, inputSize);
    this.b1 = NeuralNetwork.randomArray(hiddenSize);
    this.w2 = NeuralNetwork.randomMatrix(outputSize, hiddenSize);
    this.b2 = NeuralNetwork.randomArray(outputSize);

    // Store last activations for live visualization
    this.lastInputs = new Array(inputSize).fill(0);
    this.lastHidden = new Array(hiddenSize).fill(0);
    this.lastOutputs = new Array(outputSize).fill(0);
  }

  static randomWeight() {
    return Math.random() * 2 - 1;
  }

  static randomArray(len) {
    const arr = new Array(len);
    for (let i = 0; i < len; i++) arr[i] = NeuralNetwork.randomWeight();
    return arr;
  }

  static randomMatrix(rows, cols) {
    const mat = new Array(rows);
    for (let r = 0; r < rows; r++) mat[r] = NeuralNetwork.randomArray(cols);
    return mat;
  }

  static tanh(x) {
    return Math.tanh(x);
  }

  static sigmoid(x) {
    return 1 / (1 + Math.exp(-Math.max(-15, Math.min(15, x))));
  }

  predict(inputs) {
    this.lastInputs = inputs.slice();

    const hidden = new Array(this.hiddenSize);
    for (let i = 0; i < this.hiddenSize; i++) {
      let sum = this.b1[i];
      const row = this.w1[i];
      for (let j = 0; j < this.inputSize; j++) {
        sum += row[j] * inputs[j];
      }
      hidden[i] = NeuralNetwork.tanh(sum);
    }
    this.lastHidden = hidden;

    const outputs = new Array(this.outputSize);
    for (let i = 0; i < this.outputSize; i++) {
      let sum = this.b2[i];
      const row = this.w2[i];
      for (let j = 0; j < this.hiddenSize; j++) {
        sum += row[j] * hidden[j];
      }
      outputs[i] = NeuralNetwork.sigmoid(sum);
    }
    this.lastOutputs = outputs;
    return outputs;
  }

  clone() {
    const copy = new NeuralNetwork(this.inputSize, this.hiddenSize, this.outputSize);
    copy.w1 = this.w1.map(r => r.slice());
    copy.b1 = this.b1.slice();
    copy.w2 = this.w2.map(r => r.slice());
    copy.b2 = this.b2.slice();
    return copy;
  }

  static crossover(a, b) {
    const child = new NeuralNetwork(a.inputSize, a.hiddenSize, a.outputSize);
    for (let i = 0; i < a.hiddenSize; i++) {
      for (let j = 0; j < a.inputSize; j++) {
        child.w1[i][j] = Math.random() < 0.5 ? a.w1[i][j] : b.w1[i][j];
      }
      child.b1[i] = Math.random() < 0.5 ? a.b1[i] : b.b1[i];
    }
    for (let i = 0; i < a.outputSize; i++) {
      for (let j = 0; j < a.hiddenSize; j++) {
        child.w2[i][j] = Math.random() < 0.5 ? a.w2[i][j] : b.w2[i][j];
      }
      child.b2[i] = Math.random() < 0.5 ? a.b2[i] : b.b2[i];
    }
    return child;
  }

  mutate(rate = 0.12, strength = 0.4) {
    const mutateVal = (v) => {
      if (Math.random() >= rate) return v;
      if (Math.random() < 0.1) return NeuralNetwork.randomWeight();
      // Approximate Gaussian noise via sum of uniforms
      const noise = ((Math.random() + Math.random() + Math.random()) / 3 - 0.5) * 2 * strength;
      return Math.max(-3, Math.min(3, v + noise));
    };

    for (let i = 0; i < this.hiddenSize; i++) {
      for (let j = 0; j < this.inputSize; j++) {
        this.w1[i][j] = mutateVal(this.w1[i][j]);
      }
      this.b1[i] = mutateVal(this.b1[i]);
    }
    for (let i = 0; i < this.outputSize; i++) {
      for (let j = 0; j < this.hiddenSize; j++) {
        this.w2[i][j] = mutateVal(this.w2[i][j]);
      }
      this.b2[i] = mutateVal(this.b2[i]);
    }
  }
}

class NeuroevolutionTrainer {
  /**
   * @param {Object} options
   * @param {number} options.populationSize
   * @param {Function} options.createLevelState - (levelIdx) => { platforms, spikes, goal, ceilingY }
   * @param {number} options.canvasWidth
   * @param {number} options.canvasHeight
   */
  constructor(options) {
    this.popSize = options.populationSize || 50;
    this.createLevelState = options.createLevelState;
    this.cvW = options.canvasWidth || 720;
    this.cvH = options.canvasHeight || 380;

    this.inputSize = 12;
    this.hiddenSize = 16;
    this.outputSize = 3; // [left, right, jump]

    this.generation = 1;
    this.levelIdx = 0;
    this.autoAdvance = true;
    this.maxFrames = 450;
    this.frameCount = 0;
    this.bestFitnessEver = 0;
    this.stagnantGens = 0;
    this.lastGenWins = 0;
    this.lastBestFitness = 0;

    this.agents = [];
    this.initPopulation();
  }

  initPopulation() {
    this.generation = 1;
    this.bestFitnessEver = 0;
    this.stagnantGens = 0;
    this.lastGenWins = 0;
    this.lastBestFitness = 0;
    const brains = [];
    for (let i = 0; i < this.popSize; i++) {
      brains.push(new NeuralNetwork(this.inputSize, this.hiddenSize, this.outputSize));
    }
    this.spawnGeneration(brains);
  }

  setLevel(idx) {
    this.levelIdx = idx;
    this.bestFitnessEver = 0;
    this.stagnantGens = 0;
    this.lastGenWins = 0;
    this.lastBestFitness = 0;
    // Reset agents onto new level keeping current brains
    const brains = this.agents.map(a => a.brain.clone());
    this.spawnGeneration(brains);
  }

  spawnGeneration(brains) {
    this.frameCount = 0;
    this.agents = brains.map((brain, idx) => {
      const world = this.createLevelState(this.levelIdx);
      return {
        id: idx,
        brain,
        player: { x: 46, y: 260, vx: 0, vy: 0, w: 24, h: 24, onGround: false, coyote: 0 },
        platforms: world.platforms,
        spikes: world.spikes,
        goal: world.goal,
        ceilingY: world.ceilingY,
        inverted: false,
        flagMoved: false,
        wrapped: false,
        alive: true,
        won: false,
        framesAlive: 0,
        maxX: 46,
        minX: 46,
        fitness: 0,
      };
    });
  }

  static rectHit(a, b) {
    return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
  }

  hasSolidGroundAt(agent, probeX, probeY) {
    for (const p of agent.platforms) {
      if (p.dropped) continue;
      if (probeX >= p.x && probeX <= p.x + p.w && probeY >= p.y - 6 && probeY <= p.y + p.h) {
        return 1;
      }
    }
    return 0;
  }

  getInputs(agent) {
    const p = agent.player;
    const g = agent.goal;

    // Nearest visible spike
    let nearSpikeDx = 1;
    let nearSpikeDy = 1;
    let minDist = Infinity;
    for (const s of agent.spikes) {
      if (s.hidden) continue;
      const dx = (s.x + s.w / 2) - (p.x + p.w / 2);
      const dy = (s.y + s.h / 2) - (p.y + p.h / 2);
      const d = dx * dx + dy * dy;
      if (d < minDist) {
        minDist = d;
        nearSpikeDx = dx / this.cvW;
        nearSpikeDy = dy / this.cvH;
      }
    }

    // Ground probes ahead (in current facing/goal direction)
    const dir = (this.levelIdx === 3 && !agent.wrapped) ? -1 : 1;
    const footY = p.y + p.h + 4;
    const groundNear = this.hasSolidGroundAt(agent, p.x + p.w / 2 + dir * 28, footY);
    const groundFar = this.hasSolidGroundAt(agent, p.x + p.w / 2 + dir * 64, footY);

    return [
      p.x / this.cvW,
      p.y / this.cvH,
      p.vx / 4.2,
      p.vy / 12,
      p.onGround ? 1 : 0,
      (g.x - p.x) / this.cvW,
      (g.y - p.y) / this.cvH,
      groundNear,
      groundFar,
      nearSpikeDx,
      nearSpikeDy,
      agent.ceilingY > -10 ? (p.y - agent.ceilingY) / this.cvH : 1,
    ];
  }

  computeFitness(agent) {
    const p = agent.player;
    const g = agent.goal;

    if (agent.won) {
      return 10000 + (this.maxFrames - agent.framesAlive) * 10;
    }

    let score = 0;
    if (this.levelIdx === 3) {
      // Level 4: must walk off left edge to wrap around to x=690, then reach goal at 645
      if (!agent.wrapped) {
        // Reward moving left toward x = -18
        score = Math.max(0, 64 - agent.minX) * 8;
      } else {
        const dist = Math.abs(p.x - g.x);
        score = 1500 + Math.max(0, 200 - dist) * 5;
      }
    } else {
      // Reward forward progress and closeness to goal
      const progress = Math.max(0, agent.maxX - 46);
      const distToGoal = Math.hypot(g.x - p.x, g.y - p.y);
      score = progress * 2.5 + Math.max(0, 700 - distToGoal) * 0.8;
    }

    // Slight survival bonus for active movement, penalty for immediate death
    if (agent.alive) score += 20;
    return Math.max(1, score);
  }

  stepAgent(agent) {
    if (!agent.alive || agent.won) return;

    agent.framesAlive++;
    const inputs = this.getInputs(agent);
    const out = agent.brain.predict(inputs);
    const keyL = out[0] > 0.55;
    const keyR = out[1] > 0.55;
    const keyJ = out[2] > 0.55;

    const p = agent.player;

    // Level 3 control inversion
    if (this.levelIdx === 2 && p.x > 215 && !agent.inverted) {
      agent.inverted = true;
    }

    const goL = agent.inverted ? keyR : keyL;
    const goR = agent.inverted ? keyL : keyR;
    if (goL) p.vx = -4.2;
    else if (goR) p.vx = 4.2;
    else p.vx *= 0.72;

    if (p.onGround) p.coyote = 6;
    else if (p.coyote > 0) p.coyote--;

    if (keyJ && p.coyote > 0) {
      p.vy = -9.6;
      p.onGround = false;
      p.coyote = 0;
    }

    p.vy = Math.min(12, p.vy + 0.52);
    p.x += p.vx;

    // Level 4 secret wrap-around
    if (this.levelIdx === 3 && p.x < -18) {
      p.x = this.cvW - 30;
      agent.wrapped = true;
    } else {
      p.x = Math.max(0, Math.min(this.cvW - p.w, p.x));
    }

    // Horizontal wall collisions
    for (const plat of agent.platforms) {
      if (plat.dropped) continue;
      if (NeuroevolutionTrainer.rectHit(p, plat)) {
        if (p.vx > 0) p.x = plat.x - p.w;
        else if (p.vx < 0) p.x = plat.x + plat.w;
      }
    }

    p.y += p.vy;
    p.onGround = false;
    for (const plat of agent.platforms) {
      if (plat.trapDrop && !plat.dropped && p.x + p.w > plat.x + 26 && p.x < plat.x + plat.w) {
        plat.dropped = true;
      }
      if (plat.dropped) continue;
      if (NeuroevolutionTrainer.rectHit(p, plat)) {
        if (p.vy > 0) {
          p.y = plat.y - p.h;
          p.vy = 0;
          p.onGround = true;
        } else if (p.vy < 0) {
          p.y = plat.y + plat.h;
          p.vy = 0;
        }
      }
    }

    // Level 1 runaway flag
    if (agent.goal.runAway && !agent.flagMoved && p.x > 470) {
      agent.flagMoved = true;
      agent.goal.x = 668;
    }

    // Level 4 falling ceiling
    if (this.levelIdx === 3) {
      agent.ceilingY += 0.36;
      if (p.y < agent.ceilingY + 24) {
        agent.alive = false;
        agent.fitness = this.computeFitness(agent);
        return;
      }
    }

    // Spikes
    for (const s of agent.spikes) {
      if (s.hidden && p.x + p.w > s.triggerX) {
        s.hidden = false;
        s.y -= 16;
      }
      if (!s.hidden && NeuroevolutionTrainer.rectHit(p, s)) {
        agent.alive = false;
        agent.fitness = this.computeFitness(agent);
        return;
      }
    }

    // Fall out of bounds
    if (p.y > this.cvH + 20) {
      agent.alive = false;
      agent.fitness = this.computeFitness(agent);
      return;
    }

    if (p.x > agent.maxX) agent.maxX = p.x;
    if (p.x < agent.minX) agent.minX = p.x;

    // Goal reached
    if (NeuroevolutionTrainer.rectHit(p, agent.goal)) {
      agent.won = true;
      agent.fitness = this.computeFitness(agent);
      return;
    }

    agent.fitness = this.computeFitness(agent);
  }

  step() {
    this.frameCount++;
    let anyActive = false;

    for (const agent of this.agents) {
      if (agent.alive && !agent.won) {
        this.stepAgent(agent);
        if (agent.alive && !agent.won) anyActive = true;
      }
    }

    if (!anyActive || this.frameCount >= this.maxFrames) {
      this.evolve();
      return true; // generation completed
    }
    return false;
  }

  selectParent(sorted) {
    // Tournament selection (k = 4)
    let best = sorted[Math.floor(Math.random() * sorted.length)];
    for (let i = 1; i < 4; i++) {
      const candidate = sorted[Math.floor(Math.random() * sorted.length)];
      if (candidate.fitness > best.fitness) best = candidate;
    }
    return best;
  }

  evolve() {
    for (const a of this.agents) {
      a.fitness = this.computeFitness(a);
    }

    const sorted = this.agents.slice().sort((a, b) => b.fitness - a.fitness);
    const wins = sorted.filter(a => a.won).length;
    this.lastGenWins = wins;
    this.lastBestFitness = Math.round(sorted[0].fitness);

    if (sorted[0].fitness > this.bestFitnessEver + 5) {
      this.bestFitnessEver = sorted[0].fitness;
      this.stagnantGens = 0;
    } else {
      this.stagnantGens++;
    }

    // Auto-advance to next level if at least 2 agents beat this level
    if (this.autoAdvance && wins >= 2 && this.levelIdx < 4) {
      this.generation++;
      this.setLevel(this.levelIdx + 1);
      return;
    }

    // Adaptive mutation rate if stagnating
    const mutRate = this.stagnantGens > 6 ? 0.25 : 0.12;
    const mutStrength = this.stagnantGens > 6 ? 0.65 : 0.38;

    const nextBrains = [];
    // Elitism: keep top 4 unchanged
    const eliteCount = Math.min(4, this.popSize);
    for (let i = 0; i < eliteCount; i++) {
      nextBrains.push(sorted[i].brain.clone());
    }

    // Fresh random immigrants if stagnant to escape local optima
    const immigrantCount = this.stagnantGens > 8 ? 5 : 2;
    for (let i = 0; i < immigrantCount && nextBrains.length < this.popSize; i++) {
      nextBrains.push(new NeuralNetwork(this.inputSize, this.hiddenSize, this.outputSize));
    }

    // Fill rest with crossover + mutation
    while (nextBrains.length < this.popSize) {
      const p1 = this.selectParent(sorted);
      const p2 = this.selectParent(sorted);
      const child = NeuralNetwork.crossover(p1.brain, p2.brain);
      child.mutate(mutRate, mutStrength);
      nextBrains.push(child);
    }

    this.generation++;
    this.spawnGeneration(nextBrains);
  }

  getBestAgent() {
    if (!this.agents.length) return null;
    let best = this.agents[0];
    for (const a of this.agents) {
      if (a.fitness > best.fitness) best = a;
    }
    return best;
  }

  getStats() {
    let alive = 0;
    let wins = 0;
    let bestFitness = 0;
    for (const a of this.agents) {
      if (a.alive && !a.won) alive++;
      if (a.won) wins++;
      if (a.fitness > bestFitness) bestFitness = a.fitness;
    }
    return {
      generation: this.generation,
      level: this.levelIdx + 1,
      alive,
      total: this.popSize,
      wins,
      lastGenWins: this.lastGenWins,
      bestFitness: Math.round(bestFitness),
      bestEver: Math.round(this.bestFitnessEver),
      frame: this.frameCount,
      maxFrames: this.maxFrames,
    };
  }
}

window.NeuralNetwork = NeuralNetwork;
window.NeuroevolutionTrainer = NeuroevolutionTrainer;
