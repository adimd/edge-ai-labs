# Lab 19: Federated learning and drift

**Block F, After deployment** · Laptop only · About 2.5 hours · Leads into Lab 20

## Aim

Simulate ten devices that learn one shared model without sending their data (federated averaging), see what uneven data does to it, then make a deployed model notice when its inputs change (drift).

**Hand in:** the FedAvg table, the figure, the drift table, your fix for the false alarms, and the exit ticket.

## Theory

**Federated learning.** Each round:

1. the server sends the current model to the devices;
2. each device trains it for a few epochs on its own data;
3. each device sends back only its weights;
4. the server averages them, weighted by how much data each device has (**FedAvg**).

Raw data never leaves the device, which helps privacy (and laws such as India's DPDP Act, 2023). It does not automatically save bandwidth: the model goes down and up every round.

**Non-IID data.** Real devices see different things (one home has many delivery visitors, another has none). When each device's data is skewed, local models pull in different directions and the average learns slowly.

**Drift.** After deployment the world changes: a sensor is remounted, a new user moves differently, the seasons change. The device has no labels, so it cannot measure accuracy. It can watch:

- **input statistics**: the mean of each feature over a window, compared with training (a z-score);
- **model confidence**: the average top probability; it falls when inputs look unfamiliar.

**Worked example (from the notes).** A feature had mean 0 and standard deviation 1 in training. A window of 30 inputs has mean 0.9. The standard error of a 30-sample mean is 1 / √30 = 0.18, so z = 0.9 / 0.18 = 4.9: drift.

## Procedure

1. Run `python labs/lab19_federated_drift/lab19.py`.
2. Section 2: fill in the table. How far is FedAvg from central training with IID data? With non-IID data?
3. Change `LOCAL_EPOCHS` to 1 and to 5. With non-IID data, do more local epochs help or hurt? Why?
4. Compare the bytes moved by FedAvg with the size of the raw data. What does federated learning really buy here?
5. Section 3: the confidence alarm fires twice before the drift. Explain why (hint: where does its reference come from?) and fix it by using held-out data (`c`) for the reference.
6. Change the drift from a gain of 1.6 to 1.2. Which alarm still notices?

## Results

| Training | Test accuracy |
| --- | --- |
| Central | |
| Each device alone, IID | |
| FedAvg, IID | |
| Each device alone, non-IID | |
| FedAvg, non-IID | |

| | Before drift | After drift |
| --- | --- | --- |
| Accuracy (needs labels) | | |
| Confidence alarms | | |
| Input alarms | | |

**What you should see:** FedAvg gets close to central training with IID data (about 0.95 vs 0.97) but falls well short with non-IID data (about 0.64). After the drift, accuracy falls to 0.7 to 0.9 and the input alarm fires on every window, with no false alarms before.

## Viva questions

1. What leaves the device in federated learning, and what never does?
2. Why does non-IID data slow FedAvg down?
3. Why can't a deployed device just measure its accuracy to detect drift?
4. Once drift is detected, what should the device do?

## Exit ticket

The doorbell is installed in 1,000 homes. Describe how you would detect that some of them have drifted, and what you would send back to improve the model, keeping privacy in mind.
