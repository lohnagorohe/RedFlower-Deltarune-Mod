// Red Flower AI
// Automatically exported regression tree
// Model: Events_extended
// Target: damage_events

function rf_predict_events(
    _attack_id,
    _previous_damage_events,
    _history_count
)
{
    if (_attack_id <= 10.5)
    {
        if (_previous_damage_events <= 2.5)
        {
            if (_history_count <= 0.5)
            {
                return 1.6666666666666667;
            }
            else
            {
                return 0.5;
            }
        }
        else
        {
            if (_history_count <= 1.5)
            {
                return 1.6666666666666667;
            }
            else
            {
                return 2.4;
            }
        }
    }
    else
    {
        if (_previous_damage_events <= 1.5)
        {
            if (_history_count <= 0.5)
            {
                return 3.6666666666666665;
            }
            else
            {
                return 1.1666666666666667;
            }
        }
        else
        {
            if (_previous_damage_events <= 3.0)
            {
                return 4.0;
            }
            else
            {
                return 4.333333333333333;
            }
        }
    }
}