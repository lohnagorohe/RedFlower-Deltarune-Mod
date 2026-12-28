// Red Flower AI - model verification

var _rf_test_actual = 0;
var _rf_test_errors = 0;

// Test 1
_rf_test_actual = rf_predict_events(10, 0, 0);
if (abs(_rf_test_actual - 1.6666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 1 FAILED: " + string(_rf_test_actual));
}

// Test 2
_rf_test_actual = rf_predict_events(10, 0, 1);
if (abs(_rf_test_actual - 0.5) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 2 FAILED: " + string(_rf_test_actual));
}

// Test 3
_rf_test_actual = rf_predict_events(10, 1, 1);
if (abs(_rf_test_actual - 0.5) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 3 FAILED: " + string(_rf_test_actual));
}

// Test 4
_rf_test_actual = rf_predict_events(10, 2, 1);
if (abs(_rf_test_actual - 0.5) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 4 FAILED: " + string(_rf_test_actual));
}

// Test 5
_rf_test_actual = rf_predict_events(10, 3, 1);
if (abs(_rf_test_actual - 1.6666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 5 FAILED: " + string(_rf_test_actual));
}

// Test 6
_rf_test_actual = rf_predict_events(10, 4, 1);
if (abs(_rf_test_actual - 1.6666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 6 FAILED: " + string(_rf_test_actual));
}

// Test 7
_rf_test_actual = rf_predict_events(10, 5, 1);
if (abs(_rf_test_actual - 1.6666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 7 FAILED: " + string(_rf_test_actual));
}

// Test 8
_rf_test_actual = rf_predict_events(10, 6, 1);
if (abs(_rf_test_actual - 1.6666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 8 FAILED: " + string(_rf_test_actual));
}

// Test 9
_rf_test_actual = rf_predict_events(10, 7, 1);
if (abs(_rf_test_actual - 1.6666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 9 FAILED: " + string(_rf_test_actual));
}

// Test 10
_rf_test_actual = rf_predict_events(10, 8, 1);
if (abs(_rf_test_actual - 1.6666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 10 FAILED: " + string(_rf_test_actual));
}

// Test 11
_rf_test_actual = rf_predict_events(10, 9, 1);
if (abs(_rf_test_actual - 1.6666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 11 FAILED: " + string(_rf_test_actual));
}

// Test 12
_rf_test_actual = rf_predict_events(10, 10, 1);
if (abs(_rf_test_actual - 1.6666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 12 FAILED: " + string(_rf_test_actual));
}

// Test 13
_rf_test_actual = rf_predict_events(10, 0, 2);
if (abs(_rf_test_actual - 0.5) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 13 FAILED: " + string(_rf_test_actual));
}

// Test 14
_rf_test_actual = rf_predict_events(10, 1, 2);
if (abs(_rf_test_actual - 0.5) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 14 FAILED: " + string(_rf_test_actual));
}

// Test 15
_rf_test_actual = rf_predict_events(10, 2, 2);
if (abs(_rf_test_actual - 0.5) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 15 FAILED: " + string(_rf_test_actual));
}

// Test 16
_rf_test_actual = rf_predict_events(10, 3, 2);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 16 FAILED: " + string(_rf_test_actual));
}

// Test 17
_rf_test_actual = rf_predict_events(10, 4, 2);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 17 FAILED: " + string(_rf_test_actual));
}

// Test 18
_rf_test_actual = rf_predict_events(10, 5, 2);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 18 FAILED: " + string(_rf_test_actual));
}

// Test 19
_rf_test_actual = rf_predict_events(10, 6, 2);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 19 FAILED: " + string(_rf_test_actual));
}

// Test 20
_rf_test_actual = rf_predict_events(10, 7, 2);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 20 FAILED: " + string(_rf_test_actual));
}

// Test 21
_rf_test_actual = rf_predict_events(10, 8, 2);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 21 FAILED: " + string(_rf_test_actual));
}

// Test 22
_rf_test_actual = rf_predict_events(10, 9, 2);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 22 FAILED: " + string(_rf_test_actual));
}

// Test 23
_rf_test_actual = rf_predict_events(10, 10, 2);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 23 FAILED: " + string(_rf_test_actual));
}

// Test 24
_rf_test_actual = rf_predict_events(10, 0, 3);
if (abs(_rf_test_actual - 0.5) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 24 FAILED: " + string(_rf_test_actual));
}

// Test 25
_rf_test_actual = rf_predict_events(10, 1, 3);
if (abs(_rf_test_actual - 0.5) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 25 FAILED: " + string(_rf_test_actual));
}

// Test 26
_rf_test_actual = rf_predict_events(10, 2, 3);
if (abs(_rf_test_actual - 0.5) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 26 FAILED: " + string(_rf_test_actual));
}

// Test 27
_rf_test_actual = rf_predict_events(10, 3, 3);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 27 FAILED: " + string(_rf_test_actual));
}

// Test 28
_rf_test_actual = rf_predict_events(10, 4, 3);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 28 FAILED: " + string(_rf_test_actual));
}

// Test 29
_rf_test_actual = rf_predict_events(10, 5, 3);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 29 FAILED: " + string(_rf_test_actual));
}

// Test 30
_rf_test_actual = rf_predict_events(10, 6, 3);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 30 FAILED: " + string(_rf_test_actual));
}

// Test 31
_rf_test_actual = rf_predict_events(10, 7, 3);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 31 FAILED: " + string(_rf_test_actual));
}

// Test 32
_rf_test_actual = rf_predict_events(10, 8, 3);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 32 FAILED: " + string(_rf_test_actual));
}

// Test 33
_rf_test_actual = rf_predict_events(10, 9, 3);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 33 FAILED: " + string(_rf_test_actual));
}

// Test 34
_rf_test_actual = rf_predict_events(10, 10, 3);
if (abs(_rf_test_actual - 2.4) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 34 FAILED: " + string(_rf_test_actual));
}

// Test 35
_rf_test_actual = rf_predict_events(11, 0, 0);
if (abs(_rf_test_actual - 3.6666666666666665) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 35 FAILED: " + string(_rf_test_actual));
}

// Test 36
_rf_test_actual = rf_predict_events(11, 0, 1);
if (abs(_rf_test_actual - 1.1666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 36 FAILED: " + string(_rf_test_actual));
}

// Test 37
_rf_test_actual = rf_predict_events(11, 1, 1);
if (abs(_rf_test_actual - 1.1666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 37 FAILED: " + string(_rf_test_actual));
}

// Test 38
_rf_test_actual = rf_predict_events(11, 2, 1);
if (abs(_rf_test_actual - 4.0) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 38 FAILED: " + string(_rf_test_actual));
}

// Test 39
_rf_test_actual = rf_predict_events(11, 3, 1);
if (abs(_rf_test_actual - 4.0) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 39 FAILED: " + string(_rf_test_actual));
}

// Test 40
_rf_test_actual = rf_predict_events(11, 4, 1);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 40 FAILED: " + string(_rf_test_actual));
}

// Test 41
_rf_test_actual = rf_predict_events(11, 5, 1);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 41 FAILED: " + string(_rf_test_actual));
}

// Test 42
_rf_test_actual = rf_predict_events(11, 6, 1);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 42 FAILED: " + string(_rf_test_actual));
}

// Test 43
_rf_test_actual = rf_predict_events(11, 7, 1);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 43 FAILED: " + string(_rf_test_actual));
}

// Test 44
_rf_test_actual = rf_predict_events(11, 8, 1);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 44 FAILED: " + string(_rf_test_actual));
}

// Test 45
_rf_test_actual = rf_predict_events(11, 9, 1);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 45 FAILED: " + string(_rf_test_actual));
}

// Test 46
_rf_test_actual = rf_predict_events(11, 10, 1);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 46 FAILED: " + string(_rf_test_actual));
}

// Test 47
_rf_test_actual = rf_predict_events(11, 0, 2);
if (abs(_rf_test_actual - 1.1666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 47 FAILED: " + string(_rf_test_actual));
}

// Test 48
_rf_test_actual = rf_predict_events(11, 1, 2);
if (abs(_rf_test_actual - 1.1666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 48 FAILED: " + string(_rf_test_actual));
}

// Test 49
_rf_test_actual = rf_predict_events(11, 2, 2);
if (abs(_rf_test_actual - 4.0) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 49 FAILED: " + string(_rf_test_actual));
}

// Test 50
_rf_test_actual = rf_predict_events(11, 3, 2);
if (abs(_rf_test_actual - 4.0) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 50 FAILED: " + string(_rf_test_actual));
}

// Test 51
_rf_test_actual = rf_predict_events(11, 4, 2);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 51 FAILED: " + string(_rf_test_actual));
}

// Test 52
_rf_test_actual = rf_predict_events(11, 5, 2);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 52 FAILED: " + string(_rf_test_actual));
}

// Test 53
_rf_test_actual = rf_predict_events(11, 6, 2);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 53 FAILED: " + string(_rf_test_actual));
}

// Test 54
_rf_test_actual = rf_predict_events(11, 7, 2);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 54 FAILED: " + string(_rf_test_actual));
}

// Test 55
_rf_test_actual = rf_predict_events(11, 8, 2);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 55 FAILED: " + string(_rf_test_actual));
}

// Test 56
_rf_test_actual = rf_predict_events(11, 9, 2);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 56 FAILED: " + string(_rf_test_actual));
}

// Test 57
_rf_test_actual = rf_predict_events(11, 10, 2);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 57 FAILED: " + string(_rf_test_actual));
}

// Test 58
_rf_test_actual = rf_predict_events(11, 0, 3);
if (abs(_rf_test_actual - 1.1666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 58 FAILED: " + string(_rf_test_actual));
}

// Test 59
_rf_test_actual = rf_predict_events(11, 1, 3);
if (abs(_rf_test_actual - 1.1666666666666667) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 59 FAILED: " + string(_rf_test_actual));
}

// Test 60
_rf_test_actual = rf_predict_events(11, 2, 3);
if (abs(_rf_test_actual - 4.0) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 60 FAILED: " + string(_rf_test_actual));
}

// Test 61
_rf_test_actual = rf_predict_events(11, 3, 3);
if (abs(_rf_test_actual - 4.0) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 61 FAILED: " + string(_rf_test_actual));
}

// Test 62
_rf_test_actual = rf_predict_events(11, 4, 3);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 62 FAILED: " + string(_rf_test_actual));
}

// Test 63
_rf_test_actual = rf_predict_events(11, 5, 3);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 63 FAILED: " + string(_rf_test_actual));
}

// Test 64
_rf_test_actual = rf_predict_events(11, 6, 3);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 64 FAILED: " + string(_rf_test_actual));
}

// Test 65
_rf_test_actual = rf_predict_events(11, 7, 3);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 65 FAILED: " + string(_rf_test_actual));
}

// Test 66
_rf_test_actual = rf_predict_events(11, 8, 3);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 66 FAILED: " + string(_rf_test_actual));
}

// Test 67
_rf_test_actual = rf_predict_events(11, 9, 3);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 67 FAILED: " + string(_rf_test_actual));
}

// Test 68
_rf_test_actual = rf_predict_events(11, 10, 3);
if (abs(_rf_test_actual - 4.333333333333333) > 1e-06)
{
    _rf_test_errors += 1;
    show_debug_message("RF test 68 FAILED: " + string(_rf_test_actual));
}

show_debug_message("RF tests passed: " + string(68 - _rf_test_errors) + "/68");