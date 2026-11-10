import { createRandomMover, createSerialPuctSearch, type Search } from '../../src/index.js';
import type { StubId } from '../models';

export function searchForStub(id: StubId): Search {
  switch (id) {
    case 'random':
      return createRandomMover();
    case 'slow':
      return createRandomMover({ thinkMs: 5000 });
    case 'stubborn':
      return createRandomMover({ thinkMs: 10_000, misbehave: 'ignore-abort' });
    case 'crash':
      return createRandomMover({ misbehave: 'throw' });
    case 'puct':
      // The worker pairs every stub id with UniformEvaluator, so this runs the real search on the placeholder evaluator
      return createSerialPuctSearch();
  }
}
