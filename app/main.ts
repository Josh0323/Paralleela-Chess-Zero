import './style.css';
import { chessUi } from './chess';
import { renderGame } from './game';

renderGame(document.getElementById('app')!, chessUi());
