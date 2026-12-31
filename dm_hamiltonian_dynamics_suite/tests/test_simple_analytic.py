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
"""Tests for simple_analytic.py."""
from absl.testing import absltest
from absl.testing import parameterized

from dm_hamiltonian_dynamics_suite.hamiltonian_systems import simple_analytic
from dm_hamiltonian_dynamics_suite.hamiltonian_systems import utils

import jax
import jax.numpy as jnp
import numpy as np


class SimpleAnalyticTest(parameterized.TestCase):

  @parameterized.parameters(simple_analytic.PotentialFreeSystem,
                            simple_analytic.KineticFreeSystem)
  def test_sampled_matrix(self, system_class):
    minimum = jnp.asarray([1.0, 3.0, 5.0])
    maximum = jnp.asarray([2.0, 4.0, 6.0])
    system = system_class(
        system_dims=3,
        eigen_values_range=utils.BoxRegion(minimum, maximum),
        init_vector_range=utils.BoxRegion(-1.0, 1.0))
    matrix = np.asarray(
        system.sample_params(10, jax.random.PRNGKey(0))["matrix"])
    np.testing.assert_allclose(matrix, matrix.swapaxes(-2, -1), atol=1e-5)
    eigen_values = np.linalg.eigvalsh(matrix)
    self.assertTrue(np.all(eigen_values >= np.asarray(minimum) - 1e-4))
    self.assertTrue(np.all(eigen_values <= np.asarray(maximum) + 1e-4))
    # The degrees of freedom are coupled.
    off_diagonal = matrix * (1.0 - np.eye(3))
    self.assertTrue(np.all(np.abs(off_diagonal).max(axis=(-2, -1)) > 1e-3))


if __name__ == "__main__":
  absltest.main()
