# LikelihoodsClusterAbundance

**Author:** Constantin Payerne
**Contact:** constantin.payerne@gmail.com

This repository is for studying cluster abundance likelihoods.

## Structure

```
LikelihoodsClusterAbundance/
├── Testing_likelihood_accuracy_with_PINOCCHIO/  # Payerne et al. (2023) [not maintained]
│   ├── modules/                                 # python modules used by this project
│   └── jobs/                                    # job files
└── Hybrid_likelihood_with_SSC/                  # Payerne et al. (2024) [not maintained]
    ├── modules/                                 # python modules used by this project
    └── jobs/                                    # job files
```

Each project carries its own copy of the python modules it uses (`modules/`), so the projects are independent. tbd

## Projects

- `Testing_likelihood_accuracy_with_PINOCCHIO/` **[not maintained]** contains the binned cluster abundance likelihood analysis presented in [Payerne et al. (2023)](https://ui.adsabs.harvard.edu/abs/2023MNRAS.520.6223P/abstract). `jobs/` contains the job files. A presentation of this work, 'Testing the likelihood accuracy for cluster abundance cosmology', was given at the [GDR on Cosmology](https://indico.ijclab.in2p3.fr/event/8881/contributions/28596/).

- `Hybrid_likelihood_with_SSC/` **[not maintained]** is dedicated to including Super-Sample Covariance in the unbinned likelihood for cluster count cosmology. `jobs/` contains the job files. This analysis is detailed in [Payerne et al. (2024)](https://ui.adsabs.harvard.edu/abs/2024arXiv240110024P/abstract) and was also presented at the [Journées Rubin LSST France](https://indico.in2p3.fr/event/30995/contributions/131829/).

- **Ongoing work:** we are now working on a full unbinned likelihood for cluster count cosmology, including Super-Sample Covariance, in a new project.

## Related work

- [Capish](https://github.com/calumhrmurray/capish) is another exploration: instead of an analytic likelihood, it uses simulation-based inference (neural density estimation with normalizing flows). Capish is a Python code that generates forward-modelled galaxy cluster catalogues, used to infer cosmology from the abundance and mean lensing mass of optically-selected clusters, accounting for the richness–mass relation, selection, super-sample covariance and correlated noise between mass proxies. This work is presented in [Payerne et al. (2026)](https://arxiv.org/abs/2602.01911), accepted in Astronomy & Astrophysics.

## Requirements

This repository uses the following dependencies:
- [NumPy](https://www.numpy.org/)
- [SciPy](https://scipy.org/)
- [Matplotlib](https://matplotlib.org/)
- [CCL](https://ccl.readthedocs.io/en/latest/)
- [PySSC](https://github.com/fabienlacasa/PySSC)
