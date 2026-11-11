import numpy as np

def handover_was_detected(
    run_data, 
    handover_time,
    prediction_window = 1.0
): 

    prior_window = run_data[
        (run_data["time_s"] >= handover_time - prediction_window)
        &
        (run_data["time_s"] < handover_time)
    ]

    return bool((prior_window["prediction"] == 1).any())

def get_alarm_episodes(run_data):

    run_data = run_data.sort_values("time_s").copy()

    episodes = []

    in_episodes = False
    start_time = None
    end_time = None

    for _, row in run_data.iterrows():

        if row["prediction"] == 1:

            if not in_episodes:
                start_time = row["time_s"]
                in_episodes = True
            
            end_time = row["time_s"]

        elif in_episodes:

            episodes.append(
                (start_time, end_time)
            )
            in_episodes = False
        
    if in_episodes:
        episodes.append(
            (start_time, end_time)
        )

    return episodes

def alarm_episode_is_useful(
    start_time,
    end_time,
    handover_times,
    prediction_window=1.0
):

    for handover_time in handover_times:
        if (
            start_time < handover_time
            <= end_time + prediction_window
        ):
         
            return True
    
    return False

def evaluate_event_warnings(validation_data, probabilities, threhold):
    if len(validation_data) != len(probabilities):
        raise ValueError("Probabilities much match validation rows.")

    evaluation_data = validation_data[
        ["run_id", "time_s", "handover_event"]
    ].copy()

    evaluation_data["prediction"] = (
        np.asarray(probabilities) >= threhold
    ).astype(int)

    detected_handovers = 0 
    useful_alarm_episodes = 0
    false_alarm_episodes = 0

    total_handovers = int(evaluation_data["handover_event"].sum())

    for run_id, run_data in evaluation_data.groupby("run_id"):

        run_data = run_data.sort_values("time_s")

        handover_times = run_data.loc[
            run_data["handover_event"] == 1,
            "time_s"
        ].to_numpy()

        for handover_time in handover_times:

            if handover_was_detected(run_data, handover_time):

                detected_handovers += 1

        episodes = get_alarm_episodes(run_data)

        for start_time, end_time in episodes:

            if alarm_episode_is_useful(start_time, end_time, handover_times):
                useful_alarm_episodes += 1

            else: 
                false_alarm_episodes += 1

    missed_handovers = total_handovers - detected_handovers

    total_alarm_episodes = (useful_alarm_episodes + false_alarm_episodes)
    
    event_recall = (detected_handovers / total_handovers 
        if total_handovers > 0 else 0.0)
    
    episode_precision = (
        useful_alarm_episodes / total_alarm_episodes
        if total_alarm_episodes > 0 else 0.0
    )

    assert 0 <= detected_handovers <= total_handovers

    assert total_alarm_episodes <= evaluation_data["prediction"].sum()

    return {
        "threshold": threhold,
        "detected_handovers": detected_handovers,
        "missed_handovers": missed_handovers,
        "event_recall": event_recall,
        "useful_alarm_episodes": useful_alarm_episodes,
        "false_alarm_episodes": false_alarm_episodes,
        "total_alarm_episodes": total_alarm_episodes,
        "episode_precision": episode_precision
    }