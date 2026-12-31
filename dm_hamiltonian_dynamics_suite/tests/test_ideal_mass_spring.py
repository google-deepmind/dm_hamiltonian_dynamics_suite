# Copyright 2020 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for ideal_mass_spring.py."""
from absl.testing import absltest

from dm_hamiltonian_dynamics_suite.hamiltonian_systems import ideal_mass_spring
from dm_hamiltonian_dynamics_suite.hamiltonian_systems import utils

import jax
import numpy as np


class IdealMassSpringTest(absltest.TestCase):

  def test_sample_y_with_several_samples(self):
    system = ideal_mass_spring.IdealMassSpring(
        k_range=utils.BoxRegion(1.0, 5.0),
        m_range=utils.BoxRegion(0.2, 2.0),
        radius_range=utils.BoxRegion(0.5, 1.0))
    key1, key2 = jax.random.split(jax.random.PRNGKey(0))
    params = system.sample_params(8, key1)
    y = system.sample_y(8, params, key2)
    self.assertEqual(y.q.shape, (8, 1))
    self.assertEqual(y.p.shape, (8, 1))
    # The energy k * r^2 / 2 determines the amplitude r of each sample.
    energy = system.parametrized_hamiltonian(0.0, y, params)
    amplitude = np.sqrt(2.0 * np.asarray(energy) / np.asarray(params["k"]))
    self.assertTrue(np.all(amplitude >= 0.5 - 1e-4))
    self.assertTrue(np.all(amplitude <= 1.0 + 1e-4))


if __name__ == "__main__":
  absltest.main()
